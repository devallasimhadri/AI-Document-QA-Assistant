
from chat_history import (
    save_message,
    get_chat_history,
    clear_chat_history
)

# Temporary test session
session_id = "test_session_001"

# Clear old test data
clear_chat_history(session_id)

# Save messages
save_message(
    session_id,
    "user",
    "What is RAG?"
)

save_message(
    session_id,
    "assistant",
    "RAG stands for Retrieval-Augmented Generation."
)

save_message(
    session_id,
    "user",
    "Why is it useful?"
)

# Retrieve messages
history = get_chat_history(session_id)

print("\nChat History:")
for message in history:
    print(message["role"], ":", message["content"])

print("\nTotal messages:", len(history))
