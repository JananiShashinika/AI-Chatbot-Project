from chatbot_core import get_product_recommendations, get_chatbot_response, products_df, model_embedding, model_gemini

print("--- Chatbot is ready! You can now ask questions about the products. ---")
print("Type 'exit' to quit.")

while True:
    user_input = input("\nYour query: ")

    if user_input.lower() == 'exit':
        print("Chatbot session ended. Goodbye!")
        break

    recommendations = get_product_recommendations(
        user_input, products_df, model_embedding)
    chatbot_response = get_chatbot_response(user_input, recommendations)

    print("\nChatbot's response:")
    print(chatbot_response)
