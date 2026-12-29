# Copyright (c) 2026, Lu Lu
# Modified by huangxiaolan 2026

"""Metadata hooks do not import frameworks, probe devices or configure CMake."""

from pathlib import Path
import os
import sys

from setuptools import Extension, find_packages, setup

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.resolve()))
# PEP 517 setup execution must add the project root before this local import.
from build_support import (  # noqa: E402
    BuildEggInfo,
    CheckedInstallLib,
    CMakeBuild,
    ConfiguredBuild,
    SourceDistribution,
    VariantBuild,
    dispatch_jit_enabled,
    enabled,
)

MEGAMOE = "experiments/megamoe/python"
latent_enabled = enabled("DEEPEP_BUILD_LATENT_MEGAMOE")
dispatch_jit = dispatch_jit_enabled()
megamoe_enabled = os.environ.get("DEEPEP_BUILD_MEGAMOE", "OFF") == "ON"
ep_gmm_fused = enabled("DEEPEP_BUILD_EP_GMM_FUSED")
packages = find_packages(include=["deep_ep", "deep_ep.*", "ascend_deepep"])
package_dir = {}
cmdclass = {
    "build": ConfiguredBuild,
    "build_ext": CMakeBuild,
    "install_lib": CheckedInstallLib,
    "sdist": SourceDistribution,
}
licenses = ["LICENSE", "third-party/deepseek-deepep.LICENSE", "third-party/cann.LICENSE"]
if dispatch_jit or megamoe_enabled or latent_enabled:
    licenses += ["third-party/deepseek-deepjit.LICENSE", "third-party/fmt/LICENSE"]
if ep_gmm_fused:
    packages += ["deep_ep_experimental", "deep_ep_experimental.ep_gmm_fused"]
    package_dir["deep_ep_experimental"] = "experiments/ep_gmm_fused/python/deep_ep_experimental"
    cmdclass["egg_info"] = BuildEggInfo
if megamoe_enabled or latent_enabled:
    if "deep_ep_experimental" not in packages:
        packages.append("deep_ep_experimental")
        package_dir["deep_ep_experimental"] = (
            MEGAMOE if megamoe_enabled else "experiments/latent_megamoe/python"
        ) + "/deep_ep_experimental"
    components = ["common"]
    if megamoe_enabled:
        components.append("megamoe")
    if latent_enabled:
        components.append("latent_megamoe")
    for component in components:
        package = "deep_ep_experimental." + component
        package_dir[package] = f"experiments/{component}/python/deep_ep_experimental/{component}"
        packages.append(package)
        packages.extend(f"{package}.{child}" for child in find_packages(where=package_dir[package]))
    cmdclass["build"] = VariantBuild
    cmdclass["egg_info"] = BuildEggInfo

setup(
    name="ascend-deepep",
    version=(ROOT / "VERSION").read_text(encoding="utf-8").strip(),
    description="DeepEP for Ascend: native runtime and optional communication/GMM operators",
    license_files=licenses,
    python_requires=">=3.11",
    packages=packages,
    package_dir=package_dir,
    package_data={
        "deep_ep_experimental.ep_gmm_fused": ["NOTICE.md", "upstream.json"],
        "deep_ep_experimental.latent_megamoe": ["*.so"],
        "deep_ep_experimental.megamoe": ["*.so"],
        "deep_ep_experimental.common.moe": ["configs/*.json"],
    },
    ext_modules=[Extension("deep_ep._C", sources=[])],
    cmdclass=cmdclass,
    zip_safe=False,
)
