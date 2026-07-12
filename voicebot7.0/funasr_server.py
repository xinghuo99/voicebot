"""
FunASR 本地 WebSocket API 服务
启动后监听本地端口，接收音频 chunk 并返回识别结果
使用 paraformer-zh-streaming 模型，模型存放在 xiaohua/voicebot/model/funasr/
"""
import os
import json
import asyncio
import numpy as np
import websockets
from websockets.server import WebSocketServerProtocol
from logger import log


class FunASRServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 10095, on_ready=None):
        self.host = host
        self.port = port
        self.on_ready = on_ready  # 服务就绪回调
        self.model = None
        self.chunk_size = [0, 10, 5]           # 600ms per chunk
        self.chunk_stride = self.chunk_size[1] * 960  # 9600 samples
        self.encoder_chunk_look_back = 4
        self.decoder_chunk_look_back = 1
        self._stop_flag = False
        self._server = None
        self._loop = None

    def load_model(self):
        from funasr import AutoModel

        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, "xiaohua", "voicebot", "model", "funasr")

        log(f"[FunASR Server] 正在加载模型到: {model_dir}")
        self.model = AutoModel(
            model="paraformer-zh-streaming",
            model_dir=model_dir,
            device="cpu",
            disable_update=True,
        )
        log("[FunASR Server] 模型加载完成")

    async def handle_client(self, websocket: WebSocketServerProtocol):
        """处理单个 WebSocket 客户端连接"""
        cache = {}
        log(f"[FunASR Server] 客户端已连接: {websocket.remote_address}")

        try:
            async for message in websocket:
                if self._stop_flag:
                    break

                if isinstance(message, bytes):
                    # 音频数据：float32 字节流
                    try:
                        audio_chunk = np.frombuffer(message, dtype=np.float32)
                    except Exception as e:
                        await websocket.send(json.dumps({"error": f"音频数据解析失败: {str(e)}"}))
                        continue

                    if len(audio_chunk) == 0:
                        continue

                    try:
                        result = self.model.generate(
                            input=audio_chunk,
                            cache=cache,
                            is_final=False,
                            chunk_size=self.chunk_size,
                            encoder_chunk_look_back=self.encoder_chunk_look_back,
                            decoder_chunk_look_back=self.decoder_chunk_look_back,
                        )

                        if result and len(result) > 0:
                            text = result[0].get("text", "")
                            if text:
                                await websocket.send(json.dumps({"text": text}, ensure_ascii=False))

                    except Exception as e:
                        await websocket.send(json.dumps({"error": f"识别失败: {str(e)}"}, ensure_ascii=False))

                elif isinstance(message, str):
                    # 控制消息
                    try:
                        msg = json.loads(message)
                    except json.JSONDecodeError:
                        continue

                    action = msg.get("action", "")
                    if action == "finish":
                        # 发送最终结果
                        try:
                            empty_chunk = np.array([], dtype=np.float32)
                            result = self.model.generate(
                                input=empty_chunk,
                                cache=cache,
                                is_final=True,
                                chunk_size=self.chunk_size,
                                encoder_chunk_look_back=self.encoder_chunk_look_back,
                                decoder_chunk_look_back=self.decoder_chunk_look_back,
                            )

                            if result and len(result) > 0:
                                text = result[0].get("text", "")
                                await websocket.send(json.dumps(
                                    {"text": text, "final": True}, ensure_ascii=False
                                ))
                        except Exception as e:
                            await websocket.send(json.dumps(
                                {"error": f"最终识别失败: {str(e)}"}, ensure_ascii=False
                            ))
                        cache = {}
                        break

        except websockets.exceptions.ConnectionClosed:
            log("[FunASR Server] 客户端断开连接")
        finally:
            log(f"[FunASR Server] 客户端已断开: {websocket.remote_address}")

    async def start(self):
        """启动 WebSocket 服务器"""
        log(f"[FunASR Server] 启动于 ws://{self.host}:{self.port}")
        self._stop_flag = False
        self._server = await websockets.serve(
            self.handle_client,
            self.host,
            self.port,
            max_size=1024 * 1024,  # 1MB max message size
        )
        log("[FunASR Server] 等待客户端连接...")

    async def shutdown(self):
        """关闭服务器"""
        self._stop_flag = True
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            log("[FunASR Server] 服务器已关闭")

    def run(self):
        """在线程中运行服务器"""
        self.load_model()
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self.start())
            # 服务启动完成，通知外部
            if self.on_ready:
                self.on_ready()
            self._loop.run_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self._loop.run_until_complete(self.shutdown())
            self._loop.close()
            self._loop = None

    def stop(self):
        """从外部线程安全地停止服务器"""
        self._stop_flag = True
        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)


if __name__ == "__main__":
    server = FunASRServer()
    server.run()