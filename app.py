from flask import Flask, render_template, request, jsonify

# Import the core chatbot logic from your existing file
from chatbot_core import get_product_recommendations, get_chatbot_response, products_df, model_embedding

app = Flask(__name__)

# This route serves the HTML page for the chatbot interface


@app.route('/')
def home():
    return render_template('index.html')

# This is the API endpoint that the JavaScript code in index.html will call


@app.route('/chat', methods=['POST'])
def chat():
    user_query = request.json.get('message')
    if user_query:
        # Get product recommendations using your core functions
        recommendations = get_product_recommendations(
            user_query, products_df, model_embedding)

        # Get the chatbot's conversational response
        chatbot_response = get_chatbot_response(user_query, recommendations)

        # Return the response as JSON data
        return jsonify({'response': chatbot_response})

    # If the request is invalid, return an error
    return jsonify({'response': 'Invalid query'}), 400


if __name__ == '__main__':
    # The app will run in debug mode, which automatically reloads on code changes
    app.run(debug=True)
