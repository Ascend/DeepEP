// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026

#pragma once

#include <acl/acl.h>
#include <hccl/hccl_types.h>
#include <hcomm/hcomm_channel.h>
#include <hcomm/hcomm_res.h>
#include <pybind11/pybind11.h>
#include "host_utils.hpp"
#include "shmem.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace deepep::megamoe {

struct DirectUrmaContext {
    struct LocalEndpoint {
        EndpointDesc descriptor{};
        EndpointHandle handle = nullptr;
        HcommMemHandle memory = nullptr;
        uint32_t port = 0;
    };

    struct EidBytes {
        uint8_t bytes[COMM_ADDR_EID_LEN]{};
    };

    static constexpr uint32_t kMaxMeshNeighbors = 64U;
    struct PeerProbe {
        uint32_t ok = 0;
        uint32_t boardId = 0;
        uint32_t hasClos = 0;
        int32_t localId = -1;
        uint64_t hostHash = 0;
        uint32_t neighborCount = 0;
        int32_t neighbors[kMaxMeshNeighbors]{};
    };

    struct PeerTarget {
        EndpointDesc descriptor{};
        uint32_t port = 0;
        EndpointDesc meshDescriptor{};
        uint32_t meshPort = 0;
    };

    uint32_t rank = 0;
    uint32_t world = 0;
    bool use_clos = false;
    std::vector<LocalEndpoint> endpoints;
    std::vector<ChannelHandle> channels;
    struct ChannelGroup {
        uint32_t start;
        uint32_t count;
    };
    std::vector<ChannelGroup> channelGroups;
    std::vector<std::string> names;
    void* dev_table = nullptr;
    uint32_t refs = 0;

    ~DirectUrmaContext() = default;

    void Destroy() noexcept
    {
        for (const auto& group : channelGroups) {
            auto* handles = channels.data() + group.start;
            if (std::all_of(handles, handles + group.count, [](ChannelHandle ch) { return ch != 0U; })) {
                HcommChannelDestroy(handles, group.count);
            } else {
                // A failed post can leave a partial group. Only destroy successfully created handles.
                for (uint32_t i = 0; i < group.count; ++i) {
                    if (handles[i] != 0U) HcommChannelDestroy(handles + i, 1U);
                }
            }
        }
        channelGroups.clear();
        channels.clear();
        names.clear();
        for (auto& ep : endpoints) {
            if (ep.memory != nullptr && ep.handle != nullptr) {
                HcommMemUnreg(ep.handle, ep.memory);
                ep.memory = nullptr;
            }
            if (ep.handle != nullptr) {
                HcommEndpointDestroy(ep.handle);
                ep.handle = nullptr;
            }
        }
        endpoints.clear();
        if (dev_table != nullptr) {
            aclrtFree(dev_table);
            dev_table = nullptr;
        }
    }

    static bool ParseHexEid(const std::string& hex, EidBytes& out)
    {
        if (hex.size() != COMM_ADDR_EID_LEN * 2U) return false;
        auto hexVal = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        for (size_t i = 0; i < COMM_ADDR_EID_LEN; ++i) {
            const int hi = hexVal(hex[2U * i]);
            const int lo = hexVal(hex[2U * i + 1U]);
            if (hi < 0 || lo < 0) return false;
            out.bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        return true;
    }

    static uint64_t HashString64(const std::string& s) noexcept
    {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= static_cast<uint64_t>(c);
            h *= 1099511628211ULL;
        }
        return h;
    }

    static bool DebugDirectUrma() noexcept
    {
        const char* raw = std::getenv("DEEPEP_MEGAMOE_URMA_DEBUG");
        return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
    }

    static uint32_t CachedBoardId(pybind11::module_& machine, int32_t phys)
    {
        static std::mutex mu;
        static std::unordered_map<int32_t, uint32_t> cache;
        {
            std::lock_guard<std::mutex> lock(mu);
            auto it = cache.find(phys);
            if (it != cache.end()) return it->second;
        }
        const uint32_t board = machine.attr("board_id")(phys).cast<uint32_t>();
        {
            std::lock_guard<std::mutex> lock(mu);
            cache[phys] = board;
        }
        return board;
    }

    // Discover Direct-WQE endpoints on Mesh+Clos PODs or a fully mapped UB mesh.
    // - Default (DEEPEP_MEGAMOE_URMA_CLOS=0): FullMesh within the mesh domain, falling back
    //   per-peer to CLOS across domains.
    // - DEEPEP_MEGAMOE_URMA_CLOS=1: 6-port CLOS + optional hybrid Mesh multi-QP on EP4/EP8.
    static bool ProbeLocalPodTopology(int32_t& outLocalId, uint32_t& outBoardId, uint64_t& outHostHash,
                                      bool& outHasClos, EndpointDesc& outClosDesc,
                                      std::unordered_map<int32_t, EndpointDesc>& outMeshDescs, bool use28 = Is28Core())
    {
        outLocalId = -1;
        outBoardId = 0U;
        outHostHash = 0ULL;
        outHasClos = false;
        outMeshDescs.clear();
        if (!Py_IsInitialized()) return false;

        int32_t devId = 0;
        if (aclrtGetDevice(&devId) != ACL_SUCCESS) return false;
        uint32_t descNum = 0;
        if (HcommEndpointGetDescNum(devId, &descNum) != 0 || descNum == 0U) return false;
        std::vector<EndpointDesc> descs;
        auto fetchDescs = [&]() {
            descs.resize(descNum);
            EndpointDescInit(descs.data(), descNum);
            return HcommEndpointGetDescs(devId, &descNum, descs.data()) == 0;
        };
        if (!use28 && !fetchDescs()) return false;

        auto findHcommDesc = [&](const EidBytes& targetEid, EndpointDesc& outDesc) -> bool {
            for (uint32_t i = 0U; i < descNum; ++i) {
                if (descs[i].protocol == COMM_PROTOCOL_UBC_CTP && descs[i].commAddr.type == COMM_ADDR_TYPE_EID &&
                    std::memcmp(descs[i].commAddr.eid, targetEid.bytes, COMM_ADDR_EID_LEN) == 0) {
                    outDesc = descs[i];
                    return true;
                }
            }
            return false;
        };

        try {
            pybind11::gil_scoped_acquire gil;
            auto machine = pybind11::module_::import("ascend_deepep._machine");
            const int32_t phys = machine.attr("physical_device")().cast<int32_t>();
            const uint32_t board = CachedBoardId(machine, phys);
            const bool meshOnly = use28 && board == 0x27U;
            if (!meshOnly) {
                if (board != 3U && board != 7U) return false;
                if (use28 && !fetchDescs()) return false;
            }
            outBoardId = board;

            pybind11::tuple rootTuple = machine.attr("read_json")("/etc/hccl_rootinfo.json").cast<pybind11::tuple>();
            pybind11::object root = rootTuple[0];
            pybind11::tuple topoTuple = machine.attr("read_json")(root["topo_file_path"]).cast<pybind11::tuple>();
            pybind11::object topo = topoTuple[0];
            if (!meshOnly && machine.attr("classify_root")(root, topo, phys).cast<std::string>() != "mesh_and_clos")
                return false;
            const std::string physStr = std::to_string(phys);

            pybind11::object rankEntry = pybind11::none();
            uint32_t matches = 0U;
            for (auto r : root["rank_list"]) {
                if (pybind11::str(r["device_id"]).cast<std::string>() == physStr) {
                    rankEntry = pybind11::reinterpret_borrow<pybind11::object>(r);
                    ++matches;
                }
            }
            if (matches != 1U || rankEntry.is_none()) return false;
            outLocalId = std::stoi(pybind11::str(rankEntry["local_id"]).cast<std::string>());

            // Identify local Mesh host domain so multi-host local_id numbering can never collide.
            std::string hostKey;
            for (auto levelObj : rankEntry["level_list"]) {
                auto level = pybind11::reinterpret_borrow<pybind11::dict>(levelObj);
                const std::string netType = pybind11::str(level["net_type"]).cast<std::string>();
                if ((netType == "MESH" || netType == "TOPO_FILE_DESC") && level.contains("net_instance_id")) {
                    const std::string inst = pybind11::str(level["net_instance_id"]).cast<std::string>();
                    if (!inst.empty()) {
                        hostKey = inst;
                        break;
                    }
                }
            }
            if (meshOnly && hostKey.empty()) return false;
            if (hostKey.empty()) {
                char hostBuf[256]{};
                if (gethostname(hostBuf, sizeof(hostBuf) - 1U) == 0 && hostBuf[0] != '\0') {
                    hostKey = hostBuf;
                } else {
                    hostKey = "local_host";
                }
            }
            const std::string topoPathStr = pybind11::str(root["topo_file_path"]).cast<std::string>();
            outHostHash = HashString64(hostKey + "|" + topoPathStr);

            // 1. Probe widest CLOS UBC_CTP endpoint (from net_type == "CLOS").
            std::string bestHex;
            size_t bestPorts = 0;
            for (auto level : rankEntry["level_list"]) {
                if (meshOnly || pybind11::str(level["net_type"]).cast<std::string>() != "CLOS") continue;
                for (auto ep : level["rank_addr_list"]) {
                    if (pybind11::str(ep["addr_type"]).cast<std::string>() != "EID") continue;
                    EidBytes candidate{};
                    const std::string hex = pybind11::str(ep["addr"]).cast<std::string>();
                    if (!ParseHexEid(hex, candidate)) continue;
                    EndpointDesc matched{};
                    EndpointDescInit(&matched, 1U);
                    if (!findHcommDesc(candidate, matched)) continue;
                    size_t validPorts = 0;
                    for (auto pObj : ep["ports"]) {
                        if (pybind11::str(pObj).cast<std::string>() != "d2h") ++validPorts;
                    }
                    if (validPorts > bestPorts) {
                        bestPorts = validPorts;
                        bestHex = hex;
                        outClosDesc = matched;
                        outHasClos = true;
                    }
                }
            }

            // 2. Map non-d2h ports under MESH / TOPO_FILE_DESC to their EIDs.
            std::unordered_map<std::string, EidBytes> portToEid;
            for (auto level : rankEntry["level_list"]) {
                const std::string netType = pybind11::str(level["net_type"]).cast<std::string>();
                if (netType != "MESH" && netType != "TOPO_FILE_DESC") continue;
                for (auto ep : level["rank_addr_list"]) {
                    if (pybind11::str(ep["addr_type"]).cast<std::string>() != "EID") continue;
                    EidBytes eid{};
                    if (!ParseHexEid(pybind11::str(ep["addr"]).cast<std::string>(), eid)) continue;
                    for (auto pObj : ep["ports"]) {
                        const std::string pName = pybind11::str(pObj).cast<std::string>();
                        if (pName != "d2h") {
                            portToEid[pName] = eid;
                        }
                    }
                }
            }

            // 3. Scan topology edge_list for direct P2P Mesh neighbors (and fallback CLOS edges).
            size_t fallbackClosPorts = 0;
            for (auto eObj : topo["edge_list"]) {
                auto e = pybind11::reinterpret_borrow<pybind11::dict>(eObj);
                if (!e.contains("local_a")) continue;
                if (meshOnly &&
                    (!e.contains("protocols") || !e.contains("link_type") || !e.contains("local_b") ||
                     !e.contains("position") || pybind11::str(e["position"]).cast<std::string>() != "DEVICE"))
                    continue;
                if (e.contains("protocols")) {
                    bool supportsUbCtp = false;
                    for (auto protoObj : e["protocols"]) {
                        const std::string proto = pybind11::str(protoObj).cast<std::string>();
                        if (proto == "UB_CTP" || proto == "UBC_CTP") {
                            supportsUbCtp = true;
                            break;
                        }
                    }
                    if (!supportsUbCtp) continue;
                }
                const bool isClosEdge =
                    (e.contains("topo_type") && pybind11::str(e["topo_type"]).cast<std::string>() == "CLOS") ||
                    !e.contains("local_b");
                if (isClosEdge) {
                    if (meshOnly) continue;
                    if (!outHasClos && std::stoi(pybind11::str(e["local_a"]).cast<std::string>()) == outLocalId &&
                        e.contains("local_a_ports")) {
                        size_t portCnt = 0;
                        for (auto pObj : e["local_a_ports"]) {
                            if (pybind11::str(pObj).cast<std::string>() != "d2h") ++portCnt;
                        }
                        if (portCnt > fallbackClosPorts) {
                            for (auto pObj : e["local_a_ports"]) {
                                auto it = portToEid.find(pybind11::str(pObj).cast<std::string>());
                                if (it == portToEid.end()) continue;
                                EndpointDesc matched{};
                                EndpointDescInit(&matched, 1U);
                                if (findHcommDesc(it->second, matched)) {
                                    outClosDesc = matched;
                                    outHasClos = true;
                                    fallbackClosPorts = portCnt;
                                    break;
                                }
                            }
                        }
                    }
                    continue;
                }
                if (e.contains("link_type") && pybind11::str(e["link_type"]).cast<std::string>() != "PEER2PEER") {
                    continue;
                }
                const int32_t la = std::stoi(pybind11::str(e["local_a"]).cast<std::string>());
                const int32_t lb = std::stoi(pybind11::str(e["local_b"]).cast<std::string>());
                if ((la == outLocalId) == (lb == outLocalId)) continue;
                const int32_t peerLocalId = (la == outLocalId) ? lb : la;
                pybind11::object myPorts = (la == outLocalId) ? e["local_a_ports"] : e["local_b_ports"];
                for (auto pObj : myPorts) {
                    const std::string pName = pybind11::str(pObj).cast<std::string>();
                    auto it = portToEid.find(pName);
                    if (it == portToEid.end()) continue;
                    EndpointDesc matched{};
                    EndpointDescInit(&matched, 1U);
                    if (meshOnly) {
                        // Enumerating all transports also resolves UBoE IPs. A device mesh
                        // only needs the local UBC_CTP EID from the port on this edge.
                        matched.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
                        matched.loc.device.devPhyId = static_cast<uint32_t>(phys);
                        matched.protocol = COMM_PROTOCOL_UBC_CTP;
                        matched.commAddr.type = COMM_ADDR_TYPE_EID;
                        std::memcpy(matched.commAddr.eid, it->second.bytes, COMM_ADDR_EID_LEN);
                    }
                    if (meshOnly || findHcommDesc(it->second, matched)) {
                        outMeshDescs[peerLocalId] = matched;
                        break;
                    }
                }
            }
            // Only accept a complete device mesh. Bootstrap also checks all participating rank pairs.
            if (meshOnly) {
                if (outMeshDescs.empty() || outMeshDescs.size() > descNum ||
                    pybind11::len(topo["peer_list"]) != outMeshDescs.size() + 1U)
                    return false;
                for (auto peer : topo["peer_list"]) {
                    const int32_t id = std::stoi(pybind11::str(peer["local_id"]).cast<std::string>());
                    if (id != outLocalId && !outMeshDescs.count(id)) return false;
                }
            }
            return outHasClos || !outMeshDescs.empty();
        } catch (const std::exception& e) {
            if (DebugDirectUrma()) {
                std::fprintf(stderr, "[DirectUrma] ProbeLocalPodTopology failed: %s\n", e.what());
            }
            return false;
        } catch (...) {
            return false;
        }
    }

    static void CheckHcomm(int rc, const char* op)
    {
        if (rc != 0) {
            throw std::runtime_error(std::string("DirectUrma ") + op + " failed: rc=" + std::to_string(rc));
        }
    }

    static void CheckAcl(aclError rc, const char* op)
    {
        if (rc != ACL_SUCCESS) {
            throw std::runtime_error(std::string("DirectUrma ") + op + " failed: acl=" + std::to_string(int(rc)));
        }
    }

    static bool HasNeighbor(const PeerProbe& probe, int32_t peerLocalId) noexcept
    {
        const uint32_t count = std::min<uint32_t>(probe.neighborCount, kMaxMeshNeighbors);
        for (uint32_t i = 0U; i < count; ++i) {
            if (probe.neighbors[i] == peerLocalId) return true;
        }
        return false;
    }

    static bool ReadPeerSymBytes(uint64_t symmetric_address, size_t scratch_offset, uint32_t peer, size_t peer_offset,
                                 void* host_dst, size_t bytes)
    {
        auto* local_base = reinterpret_cast<uint8_t*>(symmetric_address);
        void* peer_sym = aclshmem_ptr(local_base, static_cast<int32_t>(peer));
        if (peer_sym != nullptr && aclrtMemcpy(host_dst, bytes, static_cast<uint8_t*>(peer_sym) + peer_offset, bytes,
                                               ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
            return true;
        }
        // Host bootstrap can exchange status even when a peer has no direct mapping.
        uint8_t* local_scratch = local_base + scratch_offset;
        aclshmem_uint8_get(local_scratch, local_base + peer_offset, bytes, static_cast<int32_t>(peer));
        return aclrtMemcpy(host_dst, bytes, local_scratch, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }

    void Init(uint32_t r, uint32_t w, uint64_t symmetric_address, uint64_t symmetric_bytes, bool clos_mode)
    {
        rank = r;
        world = w;
        use_clos = clos_mode;
        constexpr size_t kProbeBytes = sizeof(PeerProbe);
        constexpr size_t kProbeScratchOff = (kProbeBytes + 511U) / 512U * 512U;
        constexpr size_t kStatusOff = kProbeBytes;
        static_assert(kStatusOff + sizeof(uint32_t) <= kProbeScratchOff);
        constexpr size_t kProbeTotalBytes = kProbeScratchOff + kProbeBytes;
        const size_t kBootBytes = static_cast<size_t>(world) * sizeof(PeerTarget);
        const size_t kBootScratchOff = (kBootBytes + 511U) / 512U * 512U;
        const size_t kBootTotalBytes = kBootScratchOff + sizeof(PeerTarget);
        const size_t kSavedBytes = std::max(kProbeTotalBytes, kBootTotalBytes);
        if (world <= 1U || symmetric_bytes < kProbeTotalBytes) return;

        int32_t localId = -1;
        uint32_t boardId = 0U;
        uint64_t hostHash = 0ULL;
        bool hasClos = false;
        EndpointDesc closDesc{};
        EndpointDescInit(&closDesc, 1U);
        std::unordered_map<int32_t, EndpointDesc> meshDescs;
        const bool use28 = Is28Core();
        const bool probeOk = ProbeLocalPodTopology(localId, boardId, hostHash, hasClos, closDesc, meshDescs, use28);

        PeerProbe localProbe{};
        if (probeOk && meshDescs.size() <= kMaxMeshNeighbors) {
            localProbe.ok = 1U;
            localProbe.boardId = boardId;
            localProbe.hasClos = hasClos ? 1U : 0U;
            localProbe.localId = localId;
            localProbe.hostHash = hostHash;
            uint32_t idx = 0U;
            for (const auto& kv : meshDescs) {
                localProbe.neighbors[idx++] = kv.first;
            }
            localProbe.neighborCount = idx;
        }

        aclrtStream stream = nullptr;
        CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

        const size_t saveLen = std::min<size_t>(kSavedBytes, static_cast<size_t>(symmetric_bytes));
        std::vector<uint8_t> savedSym(saveLen, 0);
        bool symSaved = false;
        try {
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "barrier0");

            CheckAcl(aclrtMemcpy(savedSym.data(), saveLen, reinterpret_cast<void*>(symmetric_address), saveLen,
                                 ACL_MEMCPY_DEVICE_TO_HOST),
                     "save_sym");
            symSaved = true;
            CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kProbeBytes, &localProbe, kProbeBytes,
                                 ACL_MEMCPY_HOST_TO_DEVICE),
                     "put_probe");
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "barrier1");

            std::vector<PeerProbe> probes(world);
            bool allPeersReady = true;
            uint32_t mapped = 1U;
            for (uint32_t p = 0U; p < world; ++p) {
                if (p == rank) {
                    probes[p] = localProbe;
                } else if (!aclshmem_ptr(reinterpret_cast<void*>(symmetric_address), static_cast<int32_t>(p)) ||
                           !ReadPeerSymBytes(symmetric_address, kProbeScratchOff, p, 0U, &probes[p], kProbeBytes)) {
                    mapped = 0U;
                    break;
                }
                if (probes[p].ok == 0U) {
                    allPeersReady = false;
                }
            }

            // Device route mailboxes use peer pointers even for the SHMEM payload fallback.
            // Agree on addressability before any rank branches into channel construction.
            CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address + kStatusOff), sizeof(mapped), &mapped,
                                 sizeof(mapped), ACL_MEMCPY_HOST_TO_DEVICE),
                     "put_mapping_status");
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "mapping_barrier");
            bool allMapped = mapped != 0U;
            for (uint32_t p = 0; p < world && allMapped; ++p) {
                if (p == rank) continue;
                uint32_t peerMapped = 0;
                allMapped = ReadPeerSymBytes(symmetric_address, kProbeScratchOff, p, kStatusOff, &peerMapped,
                                             sizeof(peerMapped)) &&
                            peerMapped != 0U;
            }
            allPeersReady &= allMapped;

            bool allHaveClos = allPeersReady;
            for (uint32_t p = 0U; p < world && allPeersReady; ++p) {
                allHaveClos &= (probes[p].hasClos != 0U);
            }

            auto isMutualMeshNeighbor = [&](uint32_t a, uint32_t b) -> bool {
                return probes[a].hostHash == probes[b].hostHash && probes[a].localId != probes[b].localId &&
                       HasNeighbor(probes[a], probes[b].localId) && HasNeighbor(probes[b], probes[a].localId);
            };
            auto wantsMeshLink = [&](uint32_t a, uint32_t b) -> bool {
                if (use_clos) return false;
                return isMutualMeshNeighbor(a, b);
            };

            bool allMeshReachable = allPeersReady;
            if (allPeersReady) {
                for (uint32_t a = 0U; a < world && allPeersReady; ++a) {
                    for (uint32_t b = 0U; b < world; ++b) {
                        if (a == b) continue;
                        const bool mutualMesh = isMutualMeshNeighbor(a, b);
                        allMeshReachable &= mutualMesh;
                        if (wantsMeshLink(a, b)) {
                            continue;
                        }
                        if (probes[a].hasClos == 0U || probes[b].hasClos == 0U) {
                            allPeersReady = false;
                            break;
                        }
                    }
                }
            }
            // Hybrid 2 CLOS + 2 Mesh multi-QP stays scoped to POD EP4/EP8 with full pairwise Mesh.
            const bool wantHybrid = use_clos && (world == 4U || world == 8U);
            const bool hybridClosMesh = wantHybrid && allPeersReady && allHaveClos && allMeshReachable;

            if (!allPeersReady) {
                aclshmemx_barrier_all_on_stream(stream);
                CheckAcl(aclrtSynchronizeStream(stream), "barrier2");
                CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), saveLen, savedSym.data(), saveLen,
                                     ACL_MEMCPY_HOST_TO_DEVICE),
                         "restore_sym");
                symSaved = false;
                aclshmemx_barrier_all_on_stream(stream);
                CheckAcl(aclrtSynchronizeStream(stream), "barrier3");
                aclrtDestroyStream(stream);
                stream = nullptr;
                if (!allMapped) throw std::runtime_error("MegaMoE URMA requires mapped SHMEM peers for route exchange");
                return;
            }

            if (kBootTotalBytes > symmetric_bytes) {
                throw std::runtime_error("DirectUrma: symmetric buffer too small for bootstrap");
            }

            auto addEndpoint = [&](const EndpointDesc& want) -> uint32_t {
                for (uint32_t idx = 0U; idx < static_cast<uint32_t>(endpoints.size()); ++idx) {
                    if (std::memcmp(endpoints[idx].descriptor.commAddr.eid, want.commAddr.eid, COMM_ADDR_EID_LEN) ==
                        0) {
                        return idx;
                    }
                }
                LocalEndpoint ep{};
                ep.descriptor = want;
                endpoints.push_back(ep);
                return static_cast<uint32_t>(endpoints.size() - 1U);
            };

            std::vector<uint32_t> peerEndpointIdx(world, 0U);
            std::vector<uint32_t> peerMeshEndpointIdx(world, 0U);
            uint32_t meshPeerCount = 0U;
            uint32_t closPeerCount = 0U;
            for (uint32_t p = 0U; p < world; ++p) {
                if (p == rank) continue;
                const bool peerUsesMesh = wantsMeshLink(rank, p);
                const EndpointDesc& want = peerUsesMesh ? meshDescs.at(probes[p].localId) : closDesc;
                peerEndpointIdx[p] = addEndpoint(want);
                if (peerUsesMesh) {
                    ++meshPeerCount;
                } else {
                    ++closPeerCount;
                }
                if (hybridClosMesh) {
                    peerMeshEndpointIdx[p] = addEndpoint(meshDescs.at(probes[p].localId));
                } else {
                    peerMeshEndpointIdx[p] = peerEndpointIdx[p];
                }
            }
            if (DebugDirectUrma() && rank == 0U) {
                std::fprintf(stderr,
                             "[DirectUrma] rank=0/%u board=0x%x use_clos=%d mesh_peers=%u "
                             "clos_peers=%u local_endpoints=%zu hybrid=%d\n",
                             world, boardId, use_clos ? 1 : 0, meshPeerCount, closPeerCount, endpoints.size(),
                             hybridClosMesh ? 1 : 0);
            }

            RegisterEndpoints(symmetric_address, symmetric_bytes, "mm_du_w", use28);
            std::vector<PeerTarget> localTargets(world);
            for (uint32_t p = 0U; p < world; ++p) {
                if (p == rank) continue;
                const auto& ep = endpoints[peerEndpointIdx[p]];
                localTargets[p].descriptor = ep.descriptor;
                localTargets[p].port = ep.port;
                const auto& mep = endpoints[peerMeshEndpointIdx[p]];
                localTargets[p].meshDescriptor = mep.descriptor;
                localTargets[p].meshPort = mep.port;
            }

            // Barrier ensures all peers finished reading PeerProbe before overwriting symmetric[0..kBootBytes).
            std::vector<PeerTarget> remoteForMe(world);
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier0");
            CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), kBootBytes, localTargets.data(),
                                 kBootBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                     "put_boot_sym");
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier1");
            for (uint32_t p = 0U; p < world; ++p) {
                if (p == rank) continue;
                if (!ReadPeerSymBytes(symmetric_address, kBootScratchOff, p,
                                      static_cast<size_t>(rank) * sizeof(PeerTarget), &remoteForMe[p],
                                      sizeof(PeerTarget))) {
                    throw std::runtime_error("DirectUrma: failed to read PeerTarget from peer " + std::to_string(p));
                }
            }
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier2");
            CheckAcl(aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), saveLen, savedSym.data(), saveLen,
                                 ACL_MEMCPY_HOST_TO_DEVICE),
                     "restore_boot_sym");
            symSaved = false;
            aclshmemx_barrier_all_on_stream(stream);
            CheckAcl(aclrtSynchronizeStream(stream), "boot_barrier3");
            aclrtDestroyStream(stream);
            stream = nullptr;

            ChannelBatch batch;
            PostChannels(batch, remoteForMe, peerEndpointIdx, peerMeshEndpointIdx, hybridClosMesh, 0);
            FinishChannels(batch, hybridClosMesh);
        } catch (...) {
            if (symSaved) {
                (void)aclrtMemcpy(reinterpret_cast<void*>(symmetric_address), saveLen, savedSym.data(), saveLen,
                                  ACL_MEMCPY_HOST_TO_DEVICE);
            }
            if (stream != nullptr) {
                aclrtDestroyStream(stream);
            }
            Destroy();
            throw;
        }
    }

    void RegisterEndpoints(uint64_t symmetric_address, uint64_t symmetric_bytes, const std::string& prefix,
                           bool use28 = Is28Core())
    {
        CommMem region{};
        region.type = COMM_MEM_TYPE_DEVICE;
        region.addr = reinterpret_cast<void*>(symmetric_address);
        region.size = symmetric_bytes;
        // On a 28-core mesh peer endpoint indices can differ in width. Hcomm sizes
        // its receive buffer from the local descriptor, so pad both ends equally.
        const size_t width = use28 ? std::to_string(world).size() : 0;
        for (uint32_t idx = 0U; idx < static_cast<uint32_t>(endpoints.size()); ++idx) {
            auto& ep = endpoints[idx];
            CheckHcomm(static_cast<int>(HcommEndpointCreate(&ep.descriptor, &ep.handle)), "HcommEndpointCreate");
            std::string id = std::to_string(idx);
            if (id.size() < width) id.insert(0, width - id.size(), '0');
            const std::string memTag = prefix + id;
            CheckHcomm(static_cast<int>(HcommMemReg(ep.handle, memTag.c_str(), &region, &ep.memory)), "HcommMemReg");
            CheckHcomm(static_cast<int>(HcommEndpointGetListenPort(ep.handle, &ep.port)), "HcommEndpointGetListenPort");
        }
    }

    // The descriptor storage outlives the asynchronous HcommChannelCreate.
    // LL coordinates rank-local failures between post and status polling.
    struct ChannelBatch {
        std::vector<uint32_t> peers;
        std::vector<HcommChannelDesc> descriptors;
        std::vector<uint32_t> tableSlots;
        bool ll = false;
    };

    static uint32_t PodQpsPerPeer(bool hybridClosMesh)
    {
        const char* raw = std::getenv("DEEPEP_MEGAMOE_URMA_QPS_PER_PEER");
        if (raw && *raw) {
            if (std::strcmp(raw, "1") == 0) return 1U;
            if (std::strcmp(raw, "2") == 0) return 2U;
            if (std::strcmp(raw, "4") == 0) return 4U;
            throw std::invalid_argument("DEEPEP_MEGAMOE_URMA_QPS_PER_PEER must be 1, 2 or 4");
        }
        return hybridClosMesh ? 4U : 1U;
    }

    void PostChannels(ChannelBatch& batch, const std::vector<PeerTarget>& remoteForMe,
                      const std::vector<uint32_t>& peerEndpointIdx, const std::vector<uint32_t>& peerMeshEndpointIdx,
                      bool hybridClosMesh, int llView)
    {
        const bool ll = llView != 0;
        batch.ll = ll;
        auto& peerRanks = batch.peers;
        peerRanks.reserve(world - 1U);
        for (uint32_t p = 0U; p < world; ++p) {
            if (ll ? p / 8 != rank / 8 : p != rank) peerRanks.push_back(p);
        }
        const uint32_t numPeers = static_cast<uint32_t>(peerRanks.size());
        const uint32_t qpsPerPeer = ll ? 2U : PodQpsPerPeer(hybridClosMesh);
        const uint32_t totalChannels = numPeers * qpsPerPeer;
        channels.assign(totalChannels, 0U);
        names.resize(totalChannels);
        auto& descs = batch.descriptors;
        descs.resize(totalChannels);
        batch.tableSlots.reserve(totalChannels);
        CheckHcomm(static_cast<int>(HcommChannelDescInit(descs.data(), totalChannels)), "HcommChannelDescInit");

        // POD posts all QPs of one endpoint together. LL keeps its two planes in
        // the original QP-major, one-channel-per-post order for cross-rank error handling.
        struct Request {
            uint32_t peer;
            uint32_t qp;
        };
        std::vector<std::vector<Request>> requests(ll ? totalChannels : endpoints.size());
        auto useSecondPlane = [&](uint32_t q) { return (ll || hybridClosMesh) && (q & 1U) != 0U; };
        auto endpointFor = [&](uint32_t p, uint32_t q) {
            return useSecondPlane(q) ? peerMeshEndpointIdx[p] : peerEndpointIdx[p];
        };
        for (uint32_t q = 0U; q < qpsPerPeer; ++q) {
            for (uint32_t ps = 0U; ps < numPeers; ++ps) {
                const uint32_t p = peerRanks[ps];
                requests[ll ? q * numPeers + ps : endpointFor(p, q)].push_back({p, q});
            }
        }

        for (const auto& group : requests) {
            if (group.empty()) continue;
            auto& ep = endpoints[endpointFor(group.front().peer, group.front().qp)];
            const uint32_t start = static_cast<uint32_t>(batch.tableSlots.size());
            const uint32_t count = static_cast<uint32_t>(group.size());
            for (const auto& request : group) {
                const uint32_t p = request.peer;
                const uint32_t q = request.qp;
                const uint32_t chIdx = static_cast<uint32_t>(batch.tableSlots.size());
                batch.tableSlots.push_back(q * world + p);
                const std::string prefix = ll          ? "mw" + std::to_string(llView) + "/" + std::to_string(q) + "/"
                                           : (q == 0U) ? "mm_du/"
                                                       : ("mm_du_q" + std::to_string(q) + "/");
                names[chIdx] = prefix + std::to_string(std::min(rank, p)) + "-" + std::to_string(std::max(rank, p));
                const bool second = useSecondPlane(q);
                auto& d = descs[chIdx];
                d.remoteEndpoint = second ? remoteForMe[p].meshDescriptor : remoteForMe[p].descriptor;
                d.notifyNum = 3;
                d.memHandles = &ep.memory;
                d.memHandleNum = 1;
                d.role = rank < p ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
                const uint32_t peerPort = second ? remoteForMe[p].meshPort : remoteForMe[p].port;
                d.port = rank < p ? ep.port : peerPort;
                d.channelName = names[chIdx].c_str();
            }
            channelGroups.push_back({start, count});
            CheckHcomm(static_cast<int>(HcommChannelCreate(ep.handle, COMM_ENGINE_AIV, descs.data() + start, count,
                                                           channels.data() + start)),
                       "HcommChannelCreate");
        }
    }

    void FinishChannels(const ChannelBatch& batch, bool hybridClosMesh)
    {
        const uint32_t numPeers = static_cast<uint32_t>(batch.peers.size());
        const uint32_t totalChannels = static_cast<uint32_t>(channels.size());
        if (!numPeers || !totalChannels || totalChannels != batch.descriptors.size() ||
            totalChannels != batch.tableSlots.size() || totalChannels % numPeers) {
            throw std::logic_error("DirectUrma requires a complete channel batch");
        }
        const uint32_t qpsPerPeer = totalChannels / numPeers;
        constexpr uint32_t kMaxReadyPolls = 60000U;
        std::vector<int32_t> statuses(totalChannels, HCOMM_CHANNEL_STATUS_CONNECTING);
        std::vector<bool> ready(channelGroups.size(), false);
        size_t pending = channelGroups.size();
        for (uint32_t poll = 0U; poll < kMaxReadyPolls && pending; ++poll) {
            for (size_t i = 0U; i < channelGroups.size(); ++i) {
                if (ready[i]) continue;
                const auto& group = channelGroups[i];
                const auto rc =
                    HcommChannelGetStatus(channels.data() + group.start, group.count, statuses.data() + group.start);
                if (rc == HCCL_E_AGAIN) continue;
                CheckHcomm(static_cast<int>(rc), "HcommChannelGetStatus");
                bool complete = true;
                for (uint32_t j = 0U; j < group.count; ++j) {
                    const int32_t status = statuses[group.start + j];
                    if (status >= HCOMM_CHANNEL_STATUS_FAILED_INTERNAL) {
                        throw std::runtime_error("DirectUrma HcommChannelGetStatus failed: status=" +
                                                 std::to_string(status));
                    }
                    complete &= status == HCOMM_CHANNEL_STATUS_READY;
                }
                if (complete) {
                    ready[i] = true;
                    --pending;
                }
            }
            if (pending) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (pending) throw std::runtime_error("DirectUrma HcommChannelGetStatus timed out");

        std::vector<ChannelHandle> table(static_cast<size_t>(qpsPerPeer) * world, 0);
        for (uint32_t i = 0U; i < totalChannels; ++i) {
            table[batch.tableSlots[i]] = channels[i];
        }
        // URMA reads the number of active QPs here. LL retains its original self-slot flag.
        table[rank] = batch.ll ? (hybridClosMesh ? 1ULL : 0ULL) : static_cast<uint64_t>(qpsPerPeer);
        const size_t tableBytes = table.size() * sizeof(ChannelHandle);
        CheckAcl(aclrtMalloc(&dev_table, tableBytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(dev_table)");
        CheckAcl(aclrtMemcpy(dev_table, tableBytes, table.data(), tableBytes, ACL_MEMCPY_HOST_TO_DEVICE),
                 "copy_dev_table");
    }
};

struct DirectUrmaCache {
    std::mutex* mu = new std::mutex();
    std::unordered_map<uint64_t, DirectUrmaContext*>* cache = new std::unordered_map<uint64_t, DirectUrmaContext*>();
};

inline DirectUrmaCache& GetDirectUrmaCache()
{
    static DirectUrmaCache instance;
    return instance;
}

inline bool UseClosDirectUrma()
{
    const char* raw = std::getenv("DEEPEP_MEGAMOE_URMA_CLOS");
    if (raw == nullptr) return false;
    const char* begin = raw;
    while (*begin == ' ' || *begin == '\t' || *begin == '\r' || *begin == '\n') ++begin;
    const char* end = begin + std::strlen(begin);
    while (end > begin && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - begin);
    if (len == 0U || (len == 1U && begin[0] == '0')) {
        return false;
    }
    if (len == 1U && begin[0] == '1') {
        return true;
    }
    throw std::invalid_argument("DEEPEP_MEGAMOE_URMA_CLOS must be 0 or 1");
}

inline uint64_t GetOrCreateDirectUrmaChannels(uint32_t rank, uint32_t world, uint64_t symmetric_address,
                                              uint64_t symmetric_bytes)
{
    // Prefer mutual FullMesh links by default. CLOS mode can use both planes on
    // fully connected EP4/EP8 PODs. Device route exchange still requires mapped peers.
    const bool useClos = UseClosDirectUrma();
    auto& state = GetDirectUrmaCache();
    std::lock_guard<std::mutex> lock(*state.mu);
    const uint64_t key = symmetric_address ^ (static_cast<uint64_t>(world) << 56);
    auto it = state.cache->find(key);
    if (it != state.cache->end()) {
        if (it->second->use_clos != useClos) {
            throw std::invalid_argument("DEEPEP_MEGAMOE_URMA_CLOS changed on active symmetric buffer");
        }
        ++it->second->refs;
        return reinterpret_cast<uint64_t>(it->second->dev_table);
    }
    auto* ctx = new DirectUrmaContext();
    try {
        ctx->Init(rank, world, symmetric_address, symmetric_bytes, useClos);
    } catch (...) {
        delete ctx;
        throw;
    }
    ctx->refs = 1U;
    (*state.cache)[key] = ctx;
    return reinterpret_cast<uint64_t>(ctx->dev_table);
}

inline void ReleaseDirectUrmaChannels(uint32_t world, uint64_t symmetric_address) noexcept
{
    auto& state = GetDirectUrmaCache();
    std::lock_guard<std::mutex> lock(*state.mu);
    const uint64_t key = symmetric_address ^ (static_cast<uint64_t>(world) << 56);
    auto it = state.cache->find(key);
    if (it == state.cache->end()) return;
    auto* ctx = it->second;
    if (ctx->refs > 0U) --ctx->refs;
    if (ctx->refs == 0U && aclshmemx_init_status() == ACLSHMEM_STATUS_IS_INITIALIZED) {
        aclrtSynchronizeDevice();
        aclshmem_barrier_all();
        ctx->Destroy();
        state.cache->erase(it);
        delete ctx;
    }
}

}  // namespace deepep::megamoe
