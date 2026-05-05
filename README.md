# Million Market Lab

基于多智能体模拟的市场仿真实验室。多个 AI Agent 在虚拟市场中交互，模拟真实市场动态。

## 功能

- 多 Agent 市场仿真（LangGraph 编排）
- 实时 WebSocket 推送市场状态
- FastAPI 后端服务
- 前端可视化展示

## 快速启动

1. 复制配置文件并填写 API Key：
   ```bash
   copy config.json.template config.json
   ```
   编辑 `config.json`，将 `api_key` 替换为你的真实 API Key。

2. 安装依赖：
   ```bash
   pip install fastapi uvicorn langchain-anthropic
   ```

3. 启动服务：
   ```bash
   start.bat
   ```
   或手动：
   ```bash
   python -m uvicorn server:app --host 127.0.0.1 --port 8000
   ```

4. 浏览器打开 http://127.0.0.1:8000

## 配置文件说明

参考 `config.json.template`，需要配置以下字段：

| 字段 | 说明 | 必填 |
|------|------|------|
| `api.base_url` | API 端点地址 | ✅ |
| `api.api_key` | API 认证密钥 | ✅ |
| `api.model` | 模型名称 | ✅ |
| `server.host` | 服务监听地址 | 可选 |
| `server.port` | 服务监听端口 | 可选 |

> ⚠️ `config.json` 包含 API Key，请勿提交到公开仓库。

## 技术栈

- 后端：Python + FastAPI + LangGraph + LangChain
- 前端：原生 HTML + JavaScript + WebSocket
- 大模型：兼容 Anthropic API
