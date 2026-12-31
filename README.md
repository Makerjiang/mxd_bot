# mxd_bot

冒险岛（MapleStory）双机/本地 KVM 视觉自动化脚本。通过屏幕采集 + YOLO 怪物识别 + 小地图定位实现寻路与战斗，输出端支持飞易来 HID 硬件键鼠、本地窗口合成键鼠与共享内存等多种通道，并带一个 localhost Web 控制台。

> 本仓库为 2026-12-31 导出的完整源码快照（不含 git 历史）。仅供个人学习研究使用。

## 目录结构

| 目录 | 说明 |
| --- | --- |
| `run_bot.py` | CLI 入口：装配 HID 网关、override 服务、运行时引擎与 Web 控制台 |
| `combat/` | 战斗引擎、状态机（FSM）、技能释放、正面目标判定 |
| `vision/` | 视觉层：YOLO 推理、主视角解析、角色锚点、朝向识别、边沿检测、状态栏读数、窗口定位 |
| `navigation/` | 世界图/平台图、路径规划、物理模型、拓扑标定与服务 |
| `map_data/` | 地图数据加载、小地图追踪、地图 OCR |
| `kvm/` | 采集与输入后端：共享内存采集、本地窗口采集、飞易来 HID、override 服务 |
| `web/` | localhost Web 控制台（`server.py` + `runtime_engine.py` + `static/`） |
| `data/` | 地图 JSON（900+ 张）、NPC/地图基础数据、小地图图片、角色锚点模板 |
| `models/` | ONNX / PT 模型权重（新训练 YOLO 37 类 + 旧版 18 类） |
| `config/` | 运行配置：`bot_config.json`、`bot_config_local.json`、物理参数、地图 OCR 别名 |
| `assets/` | 拓扑缓存与自定义拓扑 |
| `tests/` | 分阶段自测脚本（phase1 ~ phase28） |

## 环境要求

- Windows 10/11，Python 3.10 / 3.11（64 位）
- 依赖见 `requirements.txt`：`numpy>=2.0`、`opencv-python>=4.8`、`onnxruntime>=1.18`

```bat
install_deps.bat     :: 安装依赖（优先使用 venv\Scripts\python.exe）
start_bot.bat        :: 启动主程序
start_web.bat        :: 只启动 Web 控制台
```

## 配置要点

`config/bot_config_local.json` 为当前机器实际使用的配置，主要项：

- `capture.backend` / `input.mode`：采集与输入通道（`local_window` 单机窗口、共享内存、飞易来 HID）
- `hid`：飞易来设备 VID `0x3553` / PID `0xFC03`
- `vision.detector_profiles`：模型权重切换（`yolo_trained` = `models/detect_20261230_215323/weights/best.onnx`）
- `combat.*`：技能键位、追击预算、平台巡逻与卡死处理参数
- `web.port`：控制台端口，默认 `127.0.0.1:8088`

## 免责声明

本项目仅用于个人学习与技术研究，请勿用于任何违反游戏服务条款或破坏游戏公平性的场景；由此产生的一切后果由使用者自行承担。
