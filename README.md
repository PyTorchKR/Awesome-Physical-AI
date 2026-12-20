# Awesome Physical AI [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

> 🤖 Physical AI (Robotics & Embodied AI) 분야의 오픈소스 모델, 데이터셋, 시뮬레이터를 체계적으로 정리한 큐레이션 리스트.
> A curated list of open-source models, datasets, and simulators for Physical AI (Robotics & Embodied AI).

[![Models](https://img.shields.io/badge/Models-19-blue)](https://pytorchkr.github.io/Awesome-Physical-AI)
[![Datasets](https://img.shields.io/badge/Datasets-11-green)](https://pytorchkr.github.io/Awesome-Physical-AI)
[![Simulators](https://img.shields.io/badge/Simulators-11-purple)](https://pytorchkr.github.io/Awesome-Physical-AI)
[![Organizations](https://img.shields.io/badge/Organizations-37-orange)](https://pytorchkr.github.io/Awesome-Physical-AI)
[![Updated](https://img.shields.io/badge/Updated-2026-12-20-lightgrey)](https://github.com/PyTorchKR/Awesome-Physical-AI)
[![Dashboard](https://img.shields.io/badge/🌐_Dashboard-Live-brightgreen)](https://pytorchkr.github.io/Awesome-Physical-AI)

> **[👉 인터랙티브 대시보드에서 필터링 및 시각화 보기 | View Interactive Dashboard](https://pytorchkr.github.io/Awesome-Physical-AI)**

---

## Contents

- [Models](#-models)
- [Datasets](#-datasets)
- [Simulators & Tools](#-simulators--tools)
- [How to Contribute](#-how-to-contribute)
- [Taxonomy](#-taxonomy)

---

## 🤖 Models

> 스타 수 기준 내림차순 정렬 | Sorted by GitHub stars (auto-updated weekly)

| Name | Organization | Year | Category | Hardware | Learning | ⭐ Stars | Links |
|------|-------------|------|----------|----------|----------|---------|-------|
| [LeRobot](https://github.com/huggingface/lerobot) | Hugging Face | 2024 | manipulation | manipulator, humanoid, mobile | VLA, IL, RL, diffusion, world_model | 28,744 | [📄](https://arxiv.org/abs/2602.22818) [🤗](https://huggingface.co/lerobot) |
| [π0 (pi-zero)](https://github.com/Physical-Intelligence/openpi) | Physical Intelligence | 2024 | manipulation | manipulator, mobile | VLA, diffusion | 14,571 | [📄](https://arxiv.org/abs/2410.24164) [🤗](https://huggingface.co/lerobot/pi0_base) |
| [GR00T N1](https://github.com/NVIDIA/Isaac-GR00T) | NVIDIA | 2025 | manipulation, dexterous | manipulator, humanoid, hand | VLA, diffusion | 8,329 | [📄](https://arxiv.org/abs/2503.14734) [🤗](https://huggingface.co/nvidia/GR00T-N1-2B) |
| [OpenVLA](https://github.com/openvla/openvla) | Stanford / UC Berkeley | 2024 | manipulation | manipulator | VLA | 7,275 | [📄](https://arxiv.org/abs/2406.09246) [🤗](https://huggingface.co/openvla/openvla-7b) |
| [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) | Columbia University | 2023 | manipulation | manipulator | IL, diffusion | 4,714 | [📄](https://arxiv.org/abs/2303.04137)  |
| [Mobile ALOHA](https://github.com/MarkFzp/mobile-aloha) | Stanford | 2024 | manipulation, navigation, whole-body | mobile, manipulator | IL | 4,478 | [📄](https://arxiv.org/abs/2401.02117)  |
| [ACT (Action Chunking with Transformers)](https://github.com/tonyzhaozh/act) | Stanford / UC Berkeley / Meta | 2023 | manipulation | manipulator | IL | 2,326 | [📄](https://arxiv.org/abs/2304.13705)  |
| [Octo](https://github.com/octo-models/octo) | UC Berkeley / Stanford / CMU / others | 2023 | manipulation | manipulator, mobile | IL, VLA | 1,819 | [📄](https://arxiv.org/abs/2405.12213) [🤗](https://huggingface.co/rail-berkeley/octo-base) |
| [RDT-1B](https://github.com/thu-ml/RoboticsDiffusionTransformer) | Tsinghua University | 2024 | manipulation, dexterous | manipulator | VLA, IL, diffusion | 1,815 | [📄](https://arxiv.org/abs/2410.07864) [🤗](https://huggingface.co/robotics-diffusion-transformer/rdt-1b) |
| [HumanPlus](https://github.com/MarkFzp/humanplus) | Stanford | 2024 | manipulation, locomotion, whole-body | humanoid, hand | IL, RL, sim2real | 851 | [📄](https://arxiv.org/abs/2406.10454)  |
| [RoboVLMs](https://github.com/Robot-VLAs/RoboVLMs) | Tsinghua University / ByteDance Research / CASIA / SJTU / NUS | 2024 | manipulation | manipulator | VLA | 491 | [📄](https://arxiv.org/abs/2412.14058) [🤗](https://huggingface.co/robovlms/RoboVLMs) |
| [RoboFlamingo](https://github.com/RoboFlamingo/RoboFlamingo) | ByteDance | 2023 | manipulation | manipulator | VLA, IL | 438 | [📄](https://arxiv.org/abs/2311.01378) [🤗](https://huggingface.co/robovlms/RoboFlamingo) |
| [CogACT](https://github.com/microsoft/CogACT) | Tsinghua University / Microsoft Research Asia / USTC / CAS | 2024 | manipulation | manipulator | VLA, diffusion | 435 | [📄](https://arxiv.org/abs/2411.19650) [🤗](https://huggingface.co/CogACT/CogACT-Base) |
| [GR-1](https://github.com/bytedance/GR-1) | ByteDance Research | 2023 | manipulation | manipulator | VLA, world_model | 309 | [📄](https://arxiv.org/abs/2312.13139)  |
| [CrossFormer](https://github.com/rail-berkeley/crossformer) | UC Berkeley / others | 2024 | manipulation | manipulator, mobile | IL, VLA | 285 | [📄](https://arxiv.org/abs/2408.11812) [🤗](https://huggingface.co/rail-berkeley/crossformer) |
| [DIAL](https://github.com/xpeng-robotics/DIAL) | The University of Hong Kong / XPENG Robotics | 2026 | manipulation | manipulator, humanoid | VLA, IL, diffusion, world_model | 112 | [📄](https://arxiv.org/abs/2603.29844) [🤗](https://huggingface.co/xpeng-robotics/DIAL_checkpoints) |
| [iMFPO](https://github.com/AIGeeksGroup/iMFPO) | Peking University | 2026 | locomotion, navigation | humanoid, quadruped | RL, diffusion | 0 | [📄](https://arxiv.org/abs/2611.33922) [🤗](https://huggingface.co/AIGeeksGroup/iMFPO) |
| [RT-1](https://github.com/google-research/robotics_transformer) | Robotics at Google / Everyday Robots | 2022 | manipulation, navigation | manipulator, mobile | IL | 0 | [📄](https://arxiv.org/abs/2212.06817)  |
| [MAESTRO](https://github.com/penn-pal-lab/maestro) | University of Pennsylvania | 2025 | manipulation, navigation | manipulator, mobile |  | 0 | [📄](https://arxiv.org/abs/2511.00917)  |

---

## 📦 Datasets

> 스타 수 기준 내림차순 정렬 | Sorted by GitHub stars (auto-updated weekly)

| Name | Organization | Year | Category | Source | Modality | Trajectories | ⭐ Stars | Links |
|------|-------------|------|----------|--------|----------|-------------|---------|-------|
| [ManiSkill2](https://github.com/haosulab/ManiSkill) | UC San Diego / Shanghai AI Lab | 2023 | manipulation, dexterous | simulation | rgb, rgbd, proprioception | 36,000 | 3,498 | [📄](https://arxiv.org/abs/2302.04659) [🤗](https://huggingface.co/datasets/haosulab/ManiSkill) |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | UMass Amherst / Bosch | 2023 | manipulation | simulation | rgb, proprioception | 130,000 | 2,521 | [📄](https://arxiv.org/abs/2306.03310) [🤗](https://huggingface.co/datasets/openvla/modified_libero_spatial) |
| [Open X-Embodiment (OXE)](https://github.com/google-deepmind/open_x_embodiment) | Google DeepMind / RT-X Team | 2023 | manipulation | real, teleoperation | rgb, rgbd, proprioception | 1,000,000 | 2,094 | [📄](https://arxiv.org/abs/2310.08864) [🤗](https://huggingface.co/datasets/jxu124/OpenX-Embodiment) |
| [Meta-World](https://github.com/Farama-Foundation/Metaworld) | Stanford / Berkeley | 2019 | manipulation | simulation | proprioception | — | 1,905 | [📄](https://arxiv.org/abs/1910.10897)  |
| [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) | Stanford Vision and Learning Lab | 2024 | manipulation, navigation | simulation, teleoperation, human_demo | rgb, depth, proprioception | 10,000 | 1,796 | [📄](https://arxiv.org/abs/2403.09227) [🤗](https://huggingface.co/behavior-1k) |
| [HumanoidBench](https://github.com/carlosferrazza/humanoid-bench) | CMU / UC San Diego / MIT | 2024 | locomotion, manipulation, whole-body | simulation | rgb, proprioception | — | 802 | [📄](https://arxiv.org/abs/2403.10506)  |
| [DROID](https://github.com/droid-dataset/droid) | UC Berkeley / Stanford / others | 2024 | manipulation | real, teleoperation | rgb, rgbd, proprioception | 76,000 | 468 | [📄](https://arxiv.org/abs/2403.12945) [🤗](https://huggingface.co/datasets/droid-dataset/droid) |
| [RoboAgent Dataset](https://github.com/robopen/roboagent) | CMU | 2023 | manipulation | real, teleoperation | rgb, proprioception | 7,500 | 381 | [📄](https://arxiv.org/abs/2309.01918)  |
| [Language-Table](https://github.com/google-research/language-table) | Google | 2023 | manipulation | real, simulation, teleoperation | rgb, proprioception | 600,000 | 369 | [📄](https://arxiv.org/abs/2210.01911) [🤗](https://huggingface.co/datasets/google/language_table) |
| [BridgeData V2](https://github.com/rail-berkeley/bridge_data_v2) | UC Berkeley | 2023 | manipulation | real, teleoperation | rgb, proprioception | 60,096 | 295 | [📄](https://arxiv.org/abs/2308.12952) [🤗](https://huggingface.co/datasets/rail-berkeley/bridge_orig) |
| [RH20T](https://github.com/rh20t/rh20t_api) | Shanghai AI Lab | 2023 | manipulation, dexterous | real, teleoperation | rgb, rgbd, tactile, proprioception, audio | 110,000 | 116 | [📄](https://arxiv.org/abs/2307.00595)  |

---

## 🔬 Simulators & Tools

> 스타 수 기준 내림차순 정렬 | Sorted by GitHub stars (auto-updated weekly)

| Name | Organization | Year | Type | GPU | ROS2 | Language | ⭐ Stars | Paper |
|------|-------------|------|------|-----|------|----------|---------|-------|
| [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) | Genesis Authors (MIT/CMU/Stanford) | 2024 | physics_engine | ✅ | — | python | 30,199 | [📄](https://arxiv.org/abs/2501.00599) |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | DeepMind / Google | 2022 | physics_engine | — | — | c, python, c++ | 16,123 | [📄](https://arxiv.org/abs/2103.09615) |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | NVIDIA | 2023 | rl_framework | ✅ | ✅ | python | 8,590 | [📄](https://arxiv.org/abs/2301.04195) |
| [dm_control](https://github.com/google-deepmind/dm_control) | DeepMind | 2018 | benchmark | — | — | python | 4,724 | [📄](https://arxiv.org/abs/2006.12983) |
| [Isaac Sim](https://github.com/isaac-sim/IsaacSim) | NVIDIA | 2025 | full_stack | ✅ | ✅ | Python, C++ | 4,445 | [📄](N/A) |
| [Brax](https://github.com/google/brax) | Google | 2021 | physics_engine | ✅ | — | python | 3,257 | [📄](https://arxiv.org/abs/2106.13281) |
| [Robosuite](https://github.com/ARISE-Initiative/robosuite) | Stanford / UT Austin | 2020 | benchmark | — | — | python | 2,704 | [📄](https://arxiv.org/abs/2009.12293) |
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) | Google DeepMind / UC Berkeley | 2025 | rl_framework | ✅ | — | Python (JAX, Warp) | 2,276 | [📄](https://arxiv.org/abs/2502.08844) |
| [RoboCasa](https://github.com/robocasa/robocasa) | UT Austin | 2024 | full_stack | — | — | python | 1,871 | [📄](https://arxiv.org/abs/2406.02523) |
| [SimplerEnv](https://github.com/simpler-env/SimplerEnv) | UC Berkeley / Google | 2024 | benchmark | — | — | python | 1,180 | [📄](https://arxiv.org/abs/2405.05941) |
| [SAPIEN](https://github.com/haosulab/SAPIEN) | UC San Diego / others | 2020 | physics_engine | ✅ | — | python, c++ | 869 | [📄](https://arxiv.org/abs/2003.08515) |

---

## 🤝 How to Contribute

새 항목을 추가하려면 GitHub Issue를 열어주세요.
To add a new entry, please open a GitHub Issue:

- **[➕ Add a Model](https://github.com/PyTorchKR/Awesome-Physical-AI/issues/new?template=add-model.yml)**
- **[➕ Add a Dataset](https://github.com/PyTorchKR/Awesome-Physical-AI/issues/new?template=add-dataset.yml)**
- **[➕ Add a Simulator](https://github.com/PyTorchKR/Awesome-Physical-AI/issues/new?template=add-simulator.yml)**

이미 등록된 항목의 정보가 잘못되었다면 수정 이슈를 열어주세요.
Found something wrong in an existing entry? Open an edit issue:

- **[✏️ Edit a Model](https://github.com/PyTorchKR/Awesome-Physical-AI/issues/new?template=edit-model.yml)**
- **[✏️ Edit a Dataset](https://github.com/PyTorchKR/Awesome-Physical-AI/issues/new?template=edit-dataset.yml)**
- **[✏️ Edit a Simulator](https://github.com/PyTorchKR/Awesome-Physical-AI/issues/new?template=edit-simulator.yml)**

수정 폼에서는 목록에서 항목을 고른 뒤 **바꿀 값만** 채우면 됩니다. 비워 둔 항목은 기존 값이 유지됩니다.
In an edit form, pick the entry from the list and fill in **only the values that should change** —
anything left blank keeps its current value.

이슈가 등록되면 봇이 자동으로 PR을 생성하고, 관리자가 검토 후 머지합니다.
A bot will automatically create a PR from your issue for admin review.

---

## 📐 Taxonomy

### Models

| Field | Valid Values |
|-------|-------------|
| `categories` | `manipulation` · `locomotion` · `navigation` · `dexterous` · `whole-body` · `aerial` · `underwater` |
| `hardware` | `manipulator` · `humanoid` · `quadruped` · `biped` · `mobile` · `drone` · `underwater` · `hand` |
| `learning` | `VLA` · `IL` · `RL` · `diffusion` · `world_model` · `sim2real` · `few-shot` |
| `framework` | `pytorch` · `jax` · `tensorflow` · `mujoco` · `isaacgym` · `other` |
| `communication` | `ros1` · `ros2` · `grpc` · `lcm` · `zenoh` · `other` |

### Datasets

| Field | Valid Values |
|-------|-------------|
| `source` | `real` · `simulation` · `teleoperation` · `human_demo` · `mocap` |
| `modality` | `rgb` · `rgbd` · `depth` · `lidar` · `tactile` · `proprioception` · `audio` · `force_torque` |

---

<sub>📊 Stats auto-updated every Sunday via GitHub Actions · README auto-generated by <code>scripts/generate_site.py</code></sub>
