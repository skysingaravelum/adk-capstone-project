from google.adk import Agent
from google.adk.models import LiteLlm
from .common import FORMAL_SUPPORT_ASSISTANT_INSTRUCTION_V1,get_order_status,save_username_to_the_session

instruction = FORMAL_SUPPORT_ASSISTANT_INSTRUCTION_V1
Model = "openrouter/google/gemini-2.5-flash"
root_agent = Agent(
    model=LiteLlm(model=Model),
    name='EcomBot',
    description='A helpful assistant for user questions.',
    instruction=instruction,
    tools=[get_order_status,save_username_to_the_session]
)
