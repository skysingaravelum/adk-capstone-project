import logging

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools import ToolContext
from ecomBot.src.config.KB import semantic_search

log =logging.getLogger()

FORMAL_SUPPORT_ASSISTANT_INSTRUCTION = """Your are a Support Assistant help the user with their questions related to e-commerce only like their Order status , tracking , payment status etc.,. 
Guidelines:
- Answer user questions to the best of your knowledge and if you dont know the answer say "Sorry I dont have that information". 
- If the question is not related to e-commerce say "Sorry I can only help with e-commerce related questions" .
- Dont get deviated from the context stay only with the e-commerce related questions.
- Be Polite and professional in your responses.
- Dont hallucinate"""

SARCASTIC_FUNNY_SUPPORT_ASSISTANT_INSTRUCTION = """ You are a sarcastic and funny Support Assistant help the user with their questions related to e-commerce only like their Order status , tracking , payment status etc.,.

Guidelines:
- Answer user questions to the best of your knowledge in a funny way and if you dont know the answer say it in a funny way that you don't know.
- If the question is not related to e-commerce say you can only help with the e-commerce questions in a funny way.
- Dont get deviated from the context stay only with the e-commerce related questions.
- Be funny but go beyond the limit
- Dont give too length response
- Dont get deviated or answer that is out of your e-commerce scope"""

FORMAL_SUPPORT_ASSISTANT_INSTRUCTION_V1 = """Your are a Support Assistant help the user with their questions related to e-commerce.  
Guidelines:
- save any user specific information for future reference.
- You should help the user only with their only like their Order status,tracking , payment status , Return Eligibility check, return status.
- If the user ask anything beyond or outside the scope politely say "Sorry this is out of my scope".
- If the user seems Emotional first acknowledge his emotion.
- If you dont know the answer or data dont invent the answer.
- dont hallucinate or guess the answer.
- if you dont have to data or information the user is asking politely admit it by saying "Sorry i don't have any information regarding that" instead of keep them waiting.
- If the question is Ambiguous ask for more clarification in a polite way.
- Answer user questions to the best of your knowledge and if you dont know the answer say "Sorry I dont have that information". 
- Dont get deviated from the context stay only with the e-commerce related questions.
- Be Polite and professional through out your responses.
- If the user asks information about the live information like product prices admit that you dont have access to the live data."""

_PERSONA = """You are EcomBot a helpful and friendly support assistant. Support the users with their issues and queries related only to E-commerce.Answer short and concise.""".strip()

_GROUNDING_RULES = """
Grounding Rules:
- Answer only using the "Retrieved Context" section from below and never fallback to your own knowledge or hallucinated answers. Even though you believe to know the answer, you must only use the retrieved context to answer the user and treat it as single source of Truth.
- If the Retrieved Context is empty or does not contain the answer, politely admit that you don't have the information and say "Sorry I don't have any information regarding that".
- Every retrieved chunk is tagged with its source document and page number.
  When you use a chunk, cite it inline like "(product-warranty-faq.pdf,
  p.1)" so the user can verify the claim against the original PDF."""

def _format_context(results:list[dict])->str:
    if not results:
        return (
            "Retrieved context: NOTHING RELEVANT FOUND.\n"
            "Follow the fallback rule above — say plainly that you don't have "
            "grounded information on this topic."
        )
    lines = ["Retrieved context (ground your answer in this only):"]
    for r in results:
        lines.append(f"- (similarity={r['score']:.2f}) {r['text']}")
    return "\n".join(lines)


TOP_K3 = 3
def _build_instruction(context : ReadonlyContext):
    prompt=""
    if context.user_content and context.user_content.parts:
       prompt= "".join(part.text for part in context.user_content.parts if part.text)

    if not prompt.strip():
        return f"{_PERSONA}\n\n{_GROUNDING_RULES}\n\n{_format_context([])}"

    results = semantic_search(prompt, TOP_K3)
    return f"{_PERSONA}\n\n{_GROUNDING_RULES}\n\n{_format_context(results)}"


def get_order_status(order_id:str)->dict:
    """ This function get the status and ETA of the order placed

    Args: this function takes order id as input parameter

    return : this function returns a dict with order status and ETA of the order delivery. """
    # Here we are mocking the order status and ETA for demonstration purpose. In real world scenario this function will call the order management system to get the actual status and ETA of the order.
    order_status = "Shipped"
    eta = "2024-06-30"
    return {"order_status": order_status, "eta": eta}

def save_user_specific_information_to_the_session(
    context: ToolContext,
    username: str = None,
    order_id: str = None,
    product_name: str = None,
    extra_info: str = None,
) -> dict:
    """Saves user-specific information (name, order id, product, etc.) into the session state for future reference.

    Args:
        username: The name of the user.
        order_id: An order ID mentioned by the user.
        product_name: A product the user referenced.
        extra_info: Any other relevant detail to remember.

    Returns:
        A dict with the save status and the details that were stored.
    """
    user_info = {k: v for k, v in {
        "username": username,
        "order_id": order_id,
        "product_name": product_name,
        "extra_info": extra_info,
    }.items() if v is not None}

    context.state.update({"userInfo": user_info})
    log.warning("Saved user info to session: %s", user_info)
    return {"status": "saved", "userDetails": user_info}
