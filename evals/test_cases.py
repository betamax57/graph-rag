"""Test cases for retrieval evaluation based on ingested data."""

TEST_CASES = [
    # Top entities - Core concepts
    {
        "id": "entity_yuno",
        "question": "What is Yuno?",
        "description": "Understanding the main company/platform"
    },
    {
        "id": "entity_payment",
        "question": "What is a payment?",
        "description": "Core payment concept"
    },
    {
        "id": "entity_transaction",
        "question": "What is a transaction?",
        "description": "Transaction concept"
    },
    {
        "id": "entity_merchant",
        "question": "What is a merchant?",
        "description": "Merchant concept"
    },

    # Technology and integrations
    {
        "id": "entity_api",
        "question": "How does the API work?",
        "description": "API usage"
    },
    {
        "id": "entity_sdk",
        "question": "How to use the SDK?",
        "description": "SDK integration"
    },
    {
        "id": "entity_webhook",
        "question": "How do webhooks work?",
        "description": "Webhook functionality"
    },
    {
        "id": "entity_3ds",
        "question": "What is 3DS authentication?",
        "description": "3DS security"
    },

    # Payment providers
    {
        "id": "entity_stripe",
        "question": "How does Stripe integration work?",
        "description": "Stripe provider"
    },
    {
        "id": "entity_mercado_pago",
        "question": "How does Mercado Pago work?",
        "description": "Mercado Pago integration"
    },

    # Relationships
    {
        "id": "relationship_yuno_merchant",
        "question": "How does Yuno relate to merchants?",
        "description": "Platform-merchant relationship"
    },
    {
        "id": "relationship_payment_method",
        "question": "What are payment methods?",
        "description": "Payment method options"
    },

    # Technical concepts
    {
        "id": "concept_authentication",
        "question": "How does authentication work?",
        "description": "Authentication process"
    },
    {
        "id": "concept_microservice",
        "question": "What are microservices?",
        "description": "Microservice architecture"
    },
    {
        "id": "concept_dashboard",
        "question": "What is the dashboard?",
        "description": "Dashboard functionality"
    },
]
