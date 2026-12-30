// A view owns both of its link planes. No rank-global channel cache here:
// Main and draft views may even have identical precision and shapes.
#include <algorithm>
#include <torch/extension.h>
#include <pybind11/stl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include "host_utils.hpp"
#include "urma_dual_path.hpp"
#include "kernels/mega_moe/common/mega_moe_window_layout.hpp"

namespace deepep::megamoe {
namespace {
// Only a direct UB memory link on a common non-Clos layer qualifies.
// SHMEM reachability alone also holds on systems using switched planes.
std::vector<uint32_t> DirectLayers(const std::string& name, uint32_t rank, uint32_t world)
{
    HcclComm comm = nullptr;
    uint32_t self = 0, size = 0, count = 0;
    uint32_t* ids = nullptr;
    if (HcclCommGetHandleWithName(name.c_str(), &comm) != HCCL_SUCCESS || !comm ||
        HcclGetRankId(comm, &self) != HCCL_SUCCESS || self != rank || HcclGetRankSize(comm, &size) != HCCL_SUCCESS ||
        size != world || HcclRankGraphGetLayers(comm, &ids, &count) != HCCL_SUCCESS || !ids || !count)
        return {};

    const std::vector<uint32_t> layers(ids, ids + count);
    std::vector<uint32_t> direct;
    for (auto layer : layers) {
        CommTopo topology = COMM_TOPO_RESERVED;
        if (HcclRankGraphGetTopoTypeByLayer(comm, layer, &topology) != HCCL_SUCCESS ||
            (topology != COMM_TOPO_CUSTOM && topology != COMM_TOPO_1DMESH))
            continue;
        bool complete = true;
        for (uint32_t peer = 0; peer < world; ++peer) {
            if (peer == rank) continue;
            CommLink* links = nullptr;
            uint32_t n = 0;
            if (HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &n) != HCCL_SUCCESS || !links ||
                !std::any_of(links, links + n, [](const CommLink& link) {
                    return link.linkAttr.hop == 1 && link.linkAttr.linkProtocol == COMM_PROTOCOL_UB_MEM &&
                           link.srcEndpointDesc.protocol == COMM_PROTOCOL_UB_MEM &&
                           link.dstEndpointDesc.protocol == COMM_PROTOCOL_UB_MEM;
                })) {
                complete = false;
                break;
            }
        }
        if (complete) direct.push_back(layer);
    }
    return direct;
}

// Hcomm owns device registration. HCCL's borrowed rank graph identifies
// which local EIDs form cross-host CLOS planes and supplies their weights.
void ResolveClos(const std::string& name, DirectUrmaContext& context)
{
    using Check = DirectUrmaContext;
    HcclComm comm = nullptr;
    Check::CheckHcomm(HcclCommGetHandleWithName(name.c_str(), &comm), "HcclCommGetHandleWithName");
    TORCH_CHECK(comm != nullptr, "Missing LL HCCL communicator");
    uint32_t rank = 0, size = 0;
    Check::CheckHcomm(HcclGetRankId(comm, &rank), "HcclGetRankId");
    Check::CheckHcomm(HcclGetRankSize(comm, &size), "HcclGetRankSize");
    TORCH_CHECK(rank == context.rank && size == context.world, "LL HCCL and SHMEM ranks must match");

    int32_t device = -1;
    Check::CheckAcl(aclrtGetDevice(&device), "aclrtGetDevice");
    uint32_t count = 0;
    Check::CheckHcomm(HcommEndpointGetDescNum(device, &count), "HcommEndpointGetDescNum");
    TORCH_CHECK(count, "No Hcomm endpoints for LL");
    std::vector<EndpointDesc> local(count);
    Check::CheckHcomm(EndpointDescInit(local.data(), count), "EndpointDescInit");
    Check::CheckHcomm(HcommEndpointGetDescs(device, &count, local.data()), "HcommEndpointGetDescs");
    local.resize(count);

    uint32_t* ids = nullptr;
    Check::CheckHcomm(HcclRankGraphGetLayers(comm, &ids, &count), "HcclRankGraphGetLayers");
    TORCH_CHECK(ids && count, "HCCL has no LL rank graph");
    // HCCL can recycle its output buffers on the next call.
    const std::vector<uint32_t> layers(ids, ids + count);
    std::vector<std::pair<EndpointAttrBwCoeff, EndpointDesc>> planes;
    for (auto layer : layers) {
        CommTopo topology = COMM_TOPO_RESERVED;
        if (HcclRankGraphGetTopoTypeByLayer(comm, layer, &topology) != HCCL_SUCCESS || topology != COMM_TOPO_CLOS)
            continue;
        CommLink* links = nullptr;
        uint32_t n = 0;
        // Use a different host even when the final host has no paired neighbour.
        const uint32_t peer = (rank ^ 8U) < size ? (rank ^ 8U) : (rank & 7U);
        Check::CheckHcomm(HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &n), "HcclRankGraphGetLinks");
        if (!links || !n) continue;
        for (const auto& link : std::vector<CommLink>(links, links + n)) {
            const auto& src = link.srcEndpointDesc;
            if (src.protocol != COMM_PROTOCOL_UBC_CTP) continue;
            // CANN 9.2 can expose this 128-bit address as IPv6 in a rank
            // graph and as EID on the device. Preserve both ABI tags.
            if (src.commAddr.type != COMM_ADDR_TYPE_EID && src.commAddr.type != COMM_ADDR_TYPE_IP_V6) continue;
            static_assert(sizeof(src.commAddr.addr6) == COMM_ADDR_EID_LEN);
            const void* address = src.commAddr.type == COMM_ADDR_TYPE_IP_V6
                                      ? static_cast<const void*>(&src.commAddr.addr6)
                                      : static_cast<const void*>(src.commAddr.eid);
            auto same = [&](const EndpointDesc& e) {
                return e.protocol == src.protocol && e.commAddr.type == COMM_ADDR_TYPE_EID &&
                       std::memcmp(address, e.commAddr.eid, COMM_ADDR_EID_LEN) == 0;
            };
            auto found = std::find_if(local.begin(), local.end(), same);
            if (found == local.end() ||
                std::any_of(planes.begin(), planes.end(), [&](const auto& plane) { return same(plane.second); }))
                continue;
            EndpointAttrBwCoeff weight{};
            Check::CheckHcomm(
                HcclRankGraphGetEndpointInfo(comm, rank, &src, ENDPOINT_ATTR_BW_COEFF, sizeof(weight), &weight),
                "LL CLOS bandwidth coefficient");
            planes.emplace_back(weight, *found);
        }
    }
    TORCH_CHECK(planes.size() == 2, "Expected two independent LL CLOS endpoints, found ", planes.size());
    if (planes[0].first < planes[1].first) std::swap(planes[0], planes[1]);
    TORCH_CHECK(planes[1].first && planes[0].first == 3ULL * planes[1].first, "Unsupported LL CLOS bandwidth pair ",
                planes[0].first, ", ", planes[1].first);
    context.endpoints[0].descriptor = planes[0].second;
    context.endpoints[1].descriptor = planes[1].second;
}

class WaveWindow {
    using Layout = MegaMoePanel::Window;
    using Target = DirectUrmaContext::PeerTarget;
    static_assert(sizeof(ChannelHandle) == sizeof(uint64_t), "AIV channel table uses 64-bit entries");

    DirectUrmaContext context_;
    DirectUrmaContext::ChannelBatch batch_;
    uint64_t base_;
    bool fp4_;
    int viewId_;
    int64_t hidden_;
    bool localReady_ = false;

public:
    // Each phase is local. The caller checks every rank's status before
    // starting the next phase, including failures before any registration.
    WaveWindow(uint64_t base, int64_t bytes, bool fp4, const std::string& name, int64_t hidden, int64_t topk,
               bool draft, uint32_t offset, uint32_t stride, bool initialize)
        // Preserve mw4/mw8 on the main model. Each draft precision needs a
        // different name on both sides of every channel, even for equal H/K.
        : base_(base), fp4_(fp4), viewId_((draft ? 10 : 0) + (fp4 ? 4 : 8)), hidden_(hidden)
    {
        TORCH_CHECK(Layout::fits(hidden, topk), "Invalid LL window hidden width or top-k");
        context_.world = aclshmem_n_pes();
        context_.rank = aclshmem_my_pe();
        TORCH_CHECK(context_.world >= 2U && context_.world <= Layout::Peers && context_.rank < context_.world &&
                        (context_.world <= 8U || context_.world % 8U == 0U) && base != 0 &&
                        Layout::validResults(hidden, topk, bytes, offset, stride) && (initialize || stride),
                    "LL requires a complete window and either one host or full eight-rank hosts");
        context_.use_clos = context_.world > 8U && (!Is28Core() || !name.empty());
        DirectUrmaContext::CheckAcl(aclrtMemset(reinterpret_cast<void*>(base), bytes, 0, Layout::Results),
                                    "clear LL directory and completion words");
        // The first invocation can use either result bank. A finite BF16
        // segment replaces its reserved marker when its transfer completes.
        const auto bankBytes = 2U * (stride ? stride : Layout::bankBytes(hidden, topk));
        if (initialize) {
            DirectUrmaContext::CheckAcl(aclrtMemset(reinterpret_cast<void*>(base + (stride ? offset : Layout::Results)),
                                                    bankBytes, 0xff, bankBytes),
                                        "initialize LL receive banks");
        }
        if (!context_.use_clos) return;
        context_.endpoints.resize(2);
        ResolveClos(name, context_);
        try {
            // Only return writes use CTP. Never expose another view's control
            // prefix through this endpoint. Queue and registration ownership
            // remain per view even though the underlying result pages coincide.
            context_.RegisterEndpoints(base + offset, stride ? bankBytes : bytes, "mw" + std::to_string(viewId_));
        } catch (...) {
            context_.Destroy();
            throw;
        }
    }

    pybind11::bytes target() const
    {
        if (!context_.use_clos) return pybind11::bytes("");
        const auto& wide = context_.endpoints.at(0);
        const auto& narrow = context_.endpoints.at(1);
        const Target value{wide.descriptor, wide.port, narrow.descriptor, narrow.port};
        return pybind11::bytes(reinterpret_cast<const char*>(&value), sizeof(value));
    }

    void post(const std::string& records, const std::vector<const WaveWindow*>& bound)
    {
        if (!context_.use_clos) {
            TORCH_CHECK(base_ && records.empty() && !localReady_, "Unexpected local LL channel exchange");
            return;
        }
        TORCH_CHECK(context_.endpoints.size() == 2 && batch_.peers.empty(), "Invalid LL post order");
        std::vector<Target> targets(context_.world);
        TORCH_CHECK(records.size() == targets.size() * sizeof(Target), "Invalid LL endpoint exchange");
        std::memcpy(targets.data(), records.data(), records.size());
        context_.PostChannels(batch_, targets, std::vector<uint32_t>(context_.world, 0U),
                              std::vector<uint32_t>(context_.world, 1U), false, viewId_);
        const auto& queues = context_.channels;
        for (auto it = queues.begin(); it != queues.end(); ++it) {
            TORCH_CHECK(*it && std::find(queues.begin(), it, *it) == it, "Missing or aliased LL channel");
            for (const auto* other : bound) {
                TORCH_CHECK(other && other->viewId_ != viewId_, "Invalid or duplicate LL view");
                const auto& previous = other->context_.channels;
                TORCH_CHECK(std::find(previous.begin(), previous.end(), *it) == previous.end(),
                            "LL views cannot share queue ownership");
            }
        }
    }

    void finish()
    {
        if (!context_.use_clos) {
            TORCH_CHECK(base_ && !localReady_, "Invalid local LL finish order");
            localReady_ = true;
            return;
        }
        TORCH_CHECK(!batch_.peers.empty() && !context_.channels.empty() && !channels(), "Invalid LL finish order");
        context_.FinishChannels(batch_, false);
    }

    uint64_t channels() const
    {
        // Local senders skip queue setup. A nonzero sentinel marks a live MTE view.
        if (!context_.use_clos) return localReady_ ? 1U : 0U;
        return reinterpret_cast<uint64_t>(context_.dev_table);
    }

    torch::Tensor input(torch::Tensor like, bool scale) const
    {
        const auto payload = hidden_ / (fp4_ ? 2U : 1U);
        const auto width = scale ? hidden_ / 32U : payload;
        const auto expected = scale  ? c10::ScalarType::Float8_e8m0fnu
                              : fp4_ ? c10::ScalarType::Byte
                                     : c10::ScalarType::Float8_e4m3fn;
        TORCH_CHECK(channels() && like.dim() == 2 && like.size(0) > 0 && like.size(0) <= Layout::Rows &&
                        like.scalar_type() == expected && like.size(1) == width && !like.is_cpu(),
                    "Invalid LL view");
        auto addr = base_ + Layout::Input + (scale ? payload * Layout::Rows : 0U);
        return torch::from_blob(reinterpret_cast<void*>(addr), like.sizes(), like.options());
    }

    int64_t transmitted() const
    {
        TORCH_CHECK(channels(), "LL window has been closed");
        if (!context_.use_clos) return 0;
        uint32_t counters[32][16]{};
        DirectUrmaContext::CheckAcl(aclrtMemcpy(counters, sizeof(counters),
                                                reinterpret_cast<const void*>(base_ + MegaMoePanel::Window::Statistics),
                                                sizeof(counters), ACL_MEMCPY_DEVICE_TO_HOST),
                                    "read completion statistics");
        int64_t sum = 0;
        for (const auto& line : counters) sum += line[0];
        return sum;
    }

    void close()
    {
        localReady_ = false;
        context_.Destroy();
        base_ = 0;
    }
    ~WaveWindow()
    {
        close();
    }
};
}  // namespace

void BindWaveWindow(pybind11::module_& mod)
{
    mod.attr("_ll_control_bytes") = MegaMoePanel::Window::Results;
    mod.def("_ll_direct_layers", &DirectLayers);
    pybind11::class_<WaveWindow>(mod, "_WaveWindow")
        .def(pybind11::init<uint64_t, int64_t, bool, const std::string&, int64_t, int64_t, bool, uint32_t, uint32_t,
                            bool>(),
             pybind11::arg("base"), pybind11::arg("bytes"), pybind11::arg("fp4"), pybind11::arg("name"),
             pybind11::arg("hidden"), pybind11::arg("topk"), pybind11::arg("draft"),
             pybind11::arg("results_offset") = 0, pybind11::arg("bank_stride") = 0, pybind11::arg("initialize") = true)
        .def("target", &WaveWindow::target)
        .def("post", &WaveWindow::post)
        .def("finish", &WaveWindow::finish)
        .def("input", &WaveWindow::input)
        .def("close", &WaveWindow::close)
        .def("transmitted", &WaveWindow::transmitted)
        .def_property_readonly("channels", &WaveWindow::channels);
}
}  // namespace deepep::megamoe
