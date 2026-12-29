import asyncio
import json
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from .schema import Command
from .training import Session

app = FastAPI()


def advance(session):
    # One owner for all mutations. Limit work between command checks.
    end = time.monotonic()+.045
    limit = session.epoch + 40
    while session.running and session.epoch < limit and time.monotonic()<end:
        session.train()


@app.websocket("/ws")
async def lab(ws: WebSocket):
    await ws.accept()
    session, version, reason = Session(), 0, "init"
    last = 0
    try:
        while True:
            try:
                if reason or not session.running or time.monotonic()-last >= .12:
                    version += 1
                    frame = dict(version=version,reason=reason or "tick",**session.snapshot())
                    await ws.send_text(json.dumps(frame,default=lambda v:v.tolist(),allow_nan=False))
                    last, reason = time.monotonic(), None
                if session.running:
                    await asyncio.to_thread(advance,session)
                    if not session.running:
                        continue
                try:
                    msg = await asyncio.wait_for(ws.receive_text(),.018 if session.running else None)
                except asyncio.TimeoutError:
                    continue
                m = Command.model_validate_json(msg)
                session = session.command(m)
                reason = m.op
            except (ValueError,IndexError,ArithmeticError) as e:
                session.running = False
                await ws.send_json({"error":str(e)[:250]})
                reason = "paused"
    except WebSocketDisconnect:
        pass


dist = Path(__file__).resolve().parents[1]/"dist"
if dist.is_dir():
    app.mount("/",StaticFiles(directory=dist,html=True))

