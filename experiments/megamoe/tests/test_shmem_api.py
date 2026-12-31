"""The SDK owns WQE layout, credits and completion state for MegaMoE."""
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_megamoe_uses_stock_shmem_apis():
    # Kernel sources may use the SDK's documented compiler switches, but
    # neither private functions/types nor DeepEP's legacy EP16 header overlay.
    forbidden = re.compile(
        r"\baclshmemi_\w+|\baclshmemx_udma_qp_(?:identity|scope|context_t|epoch_\w+|"
        r"prepare_\w+|publish_\w+|submit_\w+)|\bdcci_cachelines\b|"
        r'#include\s*[<"][^>"]*(?:shmem_device_\w+\.hpp|rdma_device_backend_\w+|shmem/src/)'
    )
    hits = []
    for directory in ("csrc", "csrc_ep32"):
        for path in (ROOT / directory).rglob("*"):
            if path.suffix in (".cpp", ".h", ".hpp"):
                hits.extend((path.relative_to(ROOT), m.group()) for m in forbidden.finditer(path.read_text()))
    assert hits == []
    assert "shmem-ep16-udma.patch" not in (ROOT / "CMakeLists.txt").read_text()
    jit = (ROOT / "csrc/jit/mega_moe_jit.cpp").read_text()
    assert 'kernel_src / "csrc"' not in jit


def test_installed_sdk_declares_every_megamoe_call():
    import os

    vendor = Path(os.environ.get("SHMEM_ROOT", ROOT.parents[1] / "third-party/shmem"))
    public = vendor / "include"
    if not (public / "shmem.h").is_file():
        pytest.skip("requires the SHMEM SDK headers")
    text = "\n".join(path.read_text() for path in public.rglob("*.h"))
    # Typed point-to-point declarations are instantiated with a name macro.
    text = text.replace("aclshmem_##NAME##_test(", "aclshmem_int32_test(")
    calls = {name for d in ("csrc", "csrc_ep32") for p in (ROOT / d).rglob("*")
             if p.suffix in (".h", ".hpp", ".cpp")
             for name in re.findall(r"\b(aclshmemx?_\w+)\s*[<(]", p.read_text())}
    assert {"aclshmemx_udma_qp_put_nbi", "aclshmemx_roce_qp_quiet"} <= calls
    assert not {name for name in calls if not re.search(rf"\b{name}\b", text)}


def test_packtail_public_batch(tmp_path):
    """Exercise the production submit loop against a recording public API."""
    import shutil
    import subprocess

    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires C++17")
    header = (ROOT / "csrc/kernels/mega_moe_ep32/packtail/dispatch.hpp").read_text()
    config = header[header.index("inline constexpr aclshmemx_udma_op_config_t deferRow"):header.index("struct Producer {")]
    begin = header.index("    unsigned localSent =")
    submit = header[begin:header.index("    // No wait for a grant", begin)]
    code = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <type_traits>
#define __aicore__
#define __gm__
#define __ubuf__
using GM_ADDR = uint8_t*;
constexpr unsigned pitch=256, rowBytes=4608, HM=1<<20, RANK_ID=0, TOKEN_ID=1, TOPK_INDEX=2;
constexpr int PIPE_MTE3=0, EVENT_ID5=5, SYNC_EVENT_ID2=2, SYNC_EVENT_ID3=3;
enum class TPosition { VECCALC };
enum class HardEvent { MTE2_S, S_MTE3, MTE3_S, S_MTE2 };
enum class MemDsbT { DDR };
template<HardEvent, int> void SyncFuncStatic() {}
template<MemDsbT> void DataSyncBarrier() {}
void trap() { assert(false); }
alignas(64) uint8_t ub[248*1024], payload[2][512*rowBytes], control[2*HM], x[20*pitch*4096];
GM_ADDR HyBase(int) {return x;}
GM_ADDR HyTx(int) {return payload[0];}
GM_ADDR HyRx(int) {return payload[1];}
GM_ADDR HyCtl(int) {return control;}
template<class T> struct LocalTensor {
    T* ptr;
    LocalTensor(TPosition, unsigned offset, unsigned n):ptr(reinterpret_cast<T*>(ub+offset)){
        assert(offset+n*sizeof(T)<=sizeof(ub));
    }
    T* GetPhyAddr(){return ptr;}
    T* operator[](int i){return ptr+i;}
    void SetValue(int i,T v){ptr[i]=v;}
    T GetValue(int i){return ptr[i];}
};
template<class T> struct GlobalTensor {T* ptr;void SetGlobalBuffer(T* p){ptr=p;}};
void DataCopy(uint32_t* dst,GlobalTensor<uint32_t> g,int n){memcpy(dst,g.ptr,4*n);}
void DataCopy(GlobalTensor<uint32_t> dst,LocalTensor<uint32_t> x,int n){memcpy(dst.ptr,x.ptr,4*n);}
struct aclshmemx_udma_op_config_t {unsigned cqe,a,b,order;};
constexpr int ACLSHMEMX_UDMA_ODR_RO=5, ACLSHMEMX_UDMA_ODR_SO=6;
constexpr aclshmemx_udma_op_config_t ACLSHMEMX_UDMA_OP_CONFIG_SO{1,0,0,6};
struct aclshmemx_submit_state_t {unsigned pending;};
struct aclshmemx_submit_t {aclshmemx_submit_state_t& state; explicit aclshmemx_submit_t(aclshmemx_submit_state_t& s):state(s){}};
struct aclshmemx_defer_t {aclshmemx_submit_state_t& state; explicit aclshmemx_defer_t(aclshmemx_submit_state_t& s):state(s){}};
unsigned grants[2][20],rows,records,submitted,run,large;
unsigned grant(unsigned d,unsigned side){return side;}
unsigned rxValue(int,unsigned side,unsigned seq,unsigned i){return grants[side][4+i];}
template<class T,int P,const aclshmemx_udma_op_config_t& C,class Op>
void aclshmemx_udma_qp_put_nbi(T* dst,T* src,uint8_t* scratch,unsigned n,int d,unsigned qp,int event,Op op){
    constexpr bool last=std::is_same_v<Op,aclshmemx_submit_t>;
    assert(C.cqe==last && d==1 && qp==0 && event==5);
    assert(scratch+64*(++op.state.pending)<=ub+65536);
    if (C.order==5) {
        assert(!last && n==4096); ++rows; ++run;
    } else {
        auto* p=reinterpret_cast<uint32_t*>(src);
        assert(C.order==6 && n==512 && p[127]==37 && p[126]==run && run>0);
        const unsigned start=p[125], side=p[0]/16;
        assert(dst==control+(start/pitch*32+16*side)*512);
        assert(grants[side][start/pitch]==(run<<16|start));
        for(unsigned j=0;j<run;++j) assert(p[j*8+4]==100+j+side);
        ++records;run=0;
    }
    if(last){++submitted;op.state.pending=0;}
}
""" + config + r"""
struct Producer {
    unsigned d=1,rank=0,seq=37,m=0,num[40]{};
    void tell(unsigned,unsigned){++large;}
    struct Index {unsigned GetValue(unsigned j){return j<<17;}};
    Index bucket(unsigned,unsigned){return {};}
""" + submit + r"""
};
int main(){
    for(unsigned side=0;side<2;++side)for(unsigned j=0;j<16;++j)
        *reinterpret_cast<uint32_t*>(payload[side]+rowBytes*j+4096)=100+j+side;
    const unsigned sizes[]={0,1,8,16,17,512};
    for(unsigned a:sizes)for(unsigned b:sizes)for(unsigned c:sizes)for(unsigned d:sizes)
    for(unsigned selected=0;selected<3;++selected){
        Producer tx;
        rows=records=submitted=run=large=0;
        unsigned counts[]={a,b,c,d},writes=0,ordered=0,overflow=0;
        tx.localSent=selected==2 ? 8 : 6;
        for(unsigned j=0;j<4;++j){
            unsigned side=j%2,e=6+j/2,n=counts[j];
            tx.num[side*20+e]=n;
            grants[side][e]=(n<<16)|(e*pitch+16*side);
            if(selected!=0 && side!=selected-1)continue;
            if(n>16)++overflow;
            else if(n){++ordered;writes+=n;}
        }
        tx.submit(6,8,selected==1);
        assert(!run && rows==writes && records==ordered && submitted==unsigned(ordered!=0) && large==overflow);
    }
}
"""
    exe = tmp_path / "public_batch"
    subprocess.run([compiler, "-std=c++17", "-O2", "-x", "c++", "-", "-o", exe], input=code, text=True, check=True)
    subprocess.run([exe], check=True)


def test_old_dispatch_compatibility_never_changes_megamoe_sdk(tmp_path):
    """Before the EP16 public-API update, only the generic EP JIT needs an overlay."""
    import importlib.util
    import os
    import shutil

    root = ROOT.parents[1]
    vendor = Path(os.environ.get("SHMEM_ROOT", root / "third-party/shmem"))
    files = ("include/shmem.h", "include/device/gm2gm/engine/shmem_device_udma.h",
             "src/device/gm2gm/engine/shmem_device_udma.hpp")
    if not all((vendor / key).is_file() for key in files):
        pytest.skip("requires the SHMEM SDK headers")
    spec = importlib.util.spec_from_file_location("build_support", root / "build_support.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    sdk = tmp_path / "shmem"
    ep = tmp_path / "csrc"
    ep.mkdir()
    for key in files:
        (sdk / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(vendor / key, sdk / key)
    dispatch = root / "deep_ep/include/deep_ep/impls/ep/dispatch_ep16.hpp"
    build._bundle_legacy_ep16_headers(dispatch, sdk, ep)
    for key in files:
        assert (sdk / key).read_bytes() == (vendor / key).read_bytes()
    symbol = "aclshmemx_udma_qp_prepare_put_batch("
    if symbol in dispatch.read_text() and symbol not in (sdk / files[1]).read_text():
        assert symbol in (ep / "device/gm2gm/engine/shmem_device_udma.h").read_text()
    modern = tmp_path / "modern_dispatch.hpp"
    modern.write_text("aclshmemx_udma_qp_put_nbi();")
    pristine = tmp_path / "modern_root"
    build._bundle_legacy_ep16_headers(modern, sdk, pristine)
    assert not pristine.exists()
