import os

import chromadb
import litellm

DOCUMENTS:list[dict[str,str]]=[
    {
        "id": "order-tracking",
        "text": (
            "Once your order is shipped, you will receive a confirmation email "
            "with a tracking number. Use the tracking link in the email or visit "
            "the 'My Orders' section of your account to get real-time updates on "
            "your delivery status."
        ),
    },
    {
        "id": "return-refund-policy",
        "text": (
            "Most items are eligible for return within 30 days of delivery, "
            "provided they are unused and in original packaging. Refunds are "
            "processed within 5–7 business days after the returned item is "
            "received and inspected at our warehouse."
        ),
    },
    {
        "id": "payment-methods",
        "text": (
            "We accept all major credit and debit cards, UPI, net banking, and "
            "popular digital wallets. For high-value orders, EMI options are "
            "available on select bank cards. All transactions are secured with "
            "256-bit SSL encryption."
        ),
    },
    {
        "id": "shipping-delivery-times",
        "text": (
            "Standard delivery typically takes 3–5 business days, while express "
            "delivery arrives within 1–2 business days at an additional charge. "
            "Delivery times may vary during sale events or public holidays. "
            "Remote pin codes may require additional transit time."
        ),
    },
    {
        "id": "order-cancellation-policy",
        "text": (
            "Orders can be cancelled free of charge within 24 hours of placement, "
            "as long as the item has not yet been dispatched. Once shipped, "
            "cancellations are not possible — you will need to initiate a return "
            "after delivery instead."
        ),
    },
    {
        "id": "packing-and-packaging",
        "text": (
            "All orders are securely packed to prevent damage in transit. "
            "Fragile items are bubble-wrapped and placed in reinforced boxes. "
            "If your package arrives visibly damaged, please photograph it before "
            "opening and raise a complaint within 48 hours of delivery."
        ),
    },
    {
        "id": "ecombot-loyalty-rewards",
        "text": (
            "EcomBot Rewards members earn points on every purchase, with double "
            "points during weekend flash sales. Accumulated points can be redeemed "
            "as a discount on future orders. Rewards status is reviewed annually "
            "based on total spending."
        ),
    },
    {
        "id": "ecombot-seller-support",
        "text": (
            "EcomBot's seller platform offers 24-hour free listing cancellation "
            "for newly listed products, provided no orders have been placed. "
            "Sellers also get access to real-time analytics, promotional tools, "
            "and dedicated account manager support after their fifth completed sale."
        ),
    },
]

EMBEDDING_MODEL = "openrouter/openai/text-embedding-3-small"

def semantic_search(query: str, top_k3 : int):
    collection = _get_collection()

    result = collection.query(query_embeddings=embed([query]),n_results=min(top_k3,collection.count()))
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    return [
        {"id": doc_id, "text": text, "score": 1.0 / (1.0 + distance)}
        for doc_id, text, distance in zip(ids, documents, distances)
    ]

_collection = None
def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.EphemeralClient()
        collection = client.get_or_create_collection(name="RAG_COLLECTION")
        collection.upsert(
            ids=[doc["id"] for doc in DOCUMENTS],
            documents=[doc["text"] for doc in DOCUMENTS],
            embeddings=embed([doc["text"] for doc in DOCUMENTS]),
        )
        _collection =collection
    return _collection

def embed(text: list[str])->list[float]:
    response = litellm.embedding(model=EMBEDDING_MODEL,
                                 input=text,
                                 api_key=os.getenv("OPENROUTER_API_KEY"))
    return [item["embedding"] for item in response.data]
