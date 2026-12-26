# Platforms

## What each backend needs

| Backend | Needs |
|---|---|
| Metal | macOS 15 or iOS 18, and a GPU of the Apple7 family (M1, A14) or newer |
| Vulkan | Version 1.3 with buffer addresses, descriptor indexing and subgroup operations |
| CUDA | A driver of NVIDIA, and a GPU of Volta (`sm_70`) or newer. CUDA's own toolkit is not needed |
| HIP | `libamdhip64` and `libhiprtc` of ROCm 6 or newer |
| CPU | AArch64 or x86-64 with SSE4.2; faster with FMA |

A backend whose driver is missing or too old lists no devices. On Apple systems Vulkan
is not used.

## What was tested

| Backend | Hardware | System |
|---|---|---|
| Metal, CPU | Apple M5 | macOS 27 |
| Vulkan | Radeon RX 9060 XT with RADV; Mesa's llvmpipe | Fedora 45 |
| HIP | Radeon RX 9060 XT | ROCm 7.2 |
| CUDA | Radeon RX 9060 XT through ZLUDA | ROCm 7.2 |
| CPU | Ryzen 9 5900XT | Fedora 45 |

Mibri has not run on NVIDIA's own hardware and driver yet: the CUDA backend was tested
through [ZLUDA](https://github.com/vosen/ZLUDA), and its programs were given to
NVIDIA's own assembler. For Windows, Android, iOS and FreeBSD only the build was
checked.

## Differences

These remain although the source is the same:

| | |
|---|---|
| `f64` | Not on Metal |
| 64-bit atomics | See `DeviceInfo::atomic64` |
| `f16` arithmetic | Done with 32 bits on CPU and CUDA, and on Vulkan devices without `shaderFloat16` |
| `f64` to `f16` | Rounded twice on Vulkan devices without `shaderFloat16` |
| Division of floats | Vulkan devices may be wrong in the last two bits |
| Subnormal `f32` | Metal and Vulkan devices may take them for zero |
| `mul_add` | Vulkan devices without `VK_KHR_shader_fma` may round twice |
| Accuracy of `sin`, `exp`, ... | Differs in the last bits |
| Rendering | In hardware on Metal and Vulkan, by kernels on CPU, CUDA and HIP. Pixels at the very edge of a triangle can differ |
| Draws that a buffer describes | On Metal, and on Vulkan devices with `drawIndirectFirstInstance` (`DeviceInfo::indirect_draws`) |
| Order of invocations | Undefined, and really different |
| Work after a failure | A fault on a CUDA device makes the driver refuse all later work of the process |

Two limits of single backends:

- Vulkan: do not copy from a render target on one queue while another queue samples it.
- HIP: atomic operations on host memory (`HostWrite`, `HostRead`) need a computer whose
  PCIe slots pass them on.

A `Dispatch::Indirect` on CUDA and HIP makes the submitting thread wait for the work
before it, because these interfaces have no such dispatch.
