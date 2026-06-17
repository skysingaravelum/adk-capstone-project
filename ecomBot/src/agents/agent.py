import asyncio
import json
import textwrap
import uuid
import logging
import sys
import os
from typing import Any

_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from google.adk import Agent, Runner
from google.adk.models import LiteLlm
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from ecomBot.src.config.db import execute
from ecomBot.src.config.reddis_client import save_session_state
from ecomBot.src.config.settings import settings

from ecomBot.src.agents.common import FORMAL_SUPPORT_ASSISTANT_INSTRUCTION_V1, get_order_status, \
    save_user_specific_information_to_the_session, _build_instruction

log = logging.getLogger("day04")
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

instruction = FORMAL_SUPPORT_ASSISTANT_INSTRUCTION_V1
APP_NAME ="ECOMBOT"
Model = "openrouter/google/gemini-2.5-flash"
root_agent = Agent(
    model=LiteLlm(model=Model),
    name='EcomBot',
    description='A helpful assistant for user questions.',
    instruction=instruction,
    tools=[get_order_status,save_user_specific_information_to_the_session]
)

rag_agent = Agent(
    model=LiteLlm(model=Model),
    name='RAG_ECOMBOT',
    description= 'A helpful assistant for user questions.',
    instruction= _build_instruction,
    tools=[get_order_status,save_user_specific_information_to_the_session]
)

def _build_message(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])

async def main():
    runner, userId, sessionId =  await make_runner(rag_agent, None, None)
    await run_repl(runner, userId, sessionId)

async def run_repl(runner:Runner,userId:str,sessionId : str)->None:
    while True:
        prompt = input("you: ").strip()

        if prompt.lower() == "q":
            break
        if prompt.lower() =="t":
            _,_,_ = await make_runner(root_agent,userId,sessionId)
            runner2, _, _ = await make_runner(root_agent,userId, sessionId)
            runner = runner2
            continue
        if not prompt:
            continue
        reply = await _ask(runner, prompt, userId, sessionId, record_history=True)
        print(f"\n  [Aria]\n{_wrap(reply)}\n")

def _wrap(text: str, width: int = 74) -> str:
    prefix = "    "
    return textwrap.fill(text, width=width, initial_indent=prefix, subsequent_indent=prefix)

async def _ask(runner :Runner,prompt:str,userid:str,sessionid:str,*,record_history:bool) -> str:
    reply = ""
    tool_events: list[dict] = []
    async  for event in runner.run_async(user_id=userid,session_id=sessionid,new_message=_build_message(prompt)):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part,"function_call") and part.function_call:
                    fc = part.function_call
                    tool_events.append({"name":fc.name,"args":dict(fc.args or {})})
        if event.is_final_response():
            if event.content and event.content.parts and event.content.parts[0].text:
                reply = event.content.parts[0].text
    reply.strip()
    if record_history:
        record_turn(userid,sessionid,"User",prompt)
        record_turn(userid,sessionid,"Model",reply,tool_events)

        try:
            session_service = runner.session_service
            sess = await session_service.get_session(
                app_name=runner.app_name, user_id=userid, session_id=sessionid
            )
            if sess and sess.state:
                save_session_state(sessionid, dict(sess.state))
        except Exception as exc:
            log.warning("Could not snapshot state to Redis: %s", exc)

    return reply

def record_turn(userid:str,sessionid:str,role:str,content:str,tool_events:list[dict[str,Any]] | None = None) -> None:
    execute(
        """
        INSERT INTO session_history (session_id, user_id, role, content, tool_calls)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (
            sessionid,
            userid,
            role,
            content,
            json.dumps(tool_events) if tool_events else None,
        ),
    )

async def make_runner(agent, userid: str | None, sessionid: str | None) -> tuple[Runner, str, str]:
    session_service = get_session_service()
    runner = Runner(agent=agent, app_name=APP_NAME, session_service=session_service)

    if userid is None or sessionid is None:
        userid = f"user-{uuid.uuid4().hex[:6]}"
        sessionid = f"session-{uuid.uuid4().hex[:8]}"
        await session_service.create_session(
            app_name=APP_NAME, user_id=userid, session_id=sessionid)
        log.info("Created new session: %s / %s", userid, sessionid)
    else:
        # Reconnect: verify the session exists, create if missing
        existing = await session_service.get_session(
            app_name=APP_NAME, user_id=userid, session_id=sessionid
        )
        if existing is None:
            await session_service.create_session(
                app_name=APP_NAME, user_id=userid, session_id=sessionid
            )
            log.info("Session not found in DB — created fresh: %s", sessionid)
        else:
            log.info("Reconnected to existing session: %s", sessionid)

    return runner, userid, sessionid


def get_session_service():
    return DatabaseSessionService(settings.adk_db_url)

if __name__ == "__main__":
    asyncio.run(main())
