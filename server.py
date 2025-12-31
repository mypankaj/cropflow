from flask import Flask, render_template, request, jsonify
import pandas as pd
import sys
import os

# Add current directory to path to import app.py correctly
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import Predictor, FarmExplainer, WeatherService, FarmiBot

app = Flask(__name__)

# Global variables for models
predictor = None
explainer = None
weather_service = None
farmi_bot = None  # Farmi chatbot
last_analysis = {}  # Store last analysis results for context

def init_models():
    global predictor, explainer, weather_service, farmi_bot
    print("[Server] Loading models...")
    
    # Initialize implementation
    try:
        predictor = Predictor()
        
        # Check for config
        model_dir = 'models'
        llm_config_path = os.path.join(model_dir, 'llm_config.pkl')
        
        if os.path.exists(llm_config_path):
            explainer = FarmExplainer.load(llm_config_path)
            print("[Server] Loaded existing LLM config")
        else:
            explainer = FarmExplainer()
            explainer.save(llm_config_path)
            print("[Server] Created new LLM config")
        
        # Initialize Weather Service
        weather_service = WeatherService()
        print("[Server] Weather service initialized")
        
        # Initialize Farmi Chatbot
        farmi_bot = FarmiBot()
        print("[Server] Farmi chatbot initialized")
            
        print("[Server] Models ready!")
    except Exception as e:
        print(f"[Server] Error processing models: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/features')
def features():
    return render_template('features.html')

@app.route('/accuracy')
def accuracy():
    return render_template('accuracy.html')

@app.route('/modals')
def modals():
    return render_template('modals.html')

@app.route('/output_structure')
def output_structure():
    return render_template('output_structure.html')

@app.route('/project_details')
def project_details():
    return render_template('project_details.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/profile')
def profile():
    return render_template('profile.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        language = data.get('language', 'en')  # Get language preference
        print(f"[API] Received data (Language: {language}): {data}")
        
        # 1. Run ML Prediction
        ml_result = predictor.predict(data)
        
        # 2. Run SINGLE comprehensive LLM call (includes weather + analysis)
        print(f"[API] Making SINGLE comprehensive API call in {language}...")
        llm_result = explainer.explain(data, ml_result, location=data.get('state', 'Punjab'), language=language)
        
        # 3. Extract weather from comprehensive response (it's now included)
        weather_data = llm_result.pop('weather', None)
        weather_impact = llm_result.pop('weather_impact', '')
        scientific_notes = llm_result.pop('scientific_notes', '')
        warning = llm_result.pop('warning', '')
        
        # 4. Combine response
        response = {
            "ml_prediction": ml_result,
            "llm_explanation": llm_result,
            "weather": weather_data,
            "weather_advice": {
                "impact": weather_impact,
                "recommendations": llm_result.get('actions', ''),
                "scientific_notes": scientific_notes,
                "warning": warning,
                "source": "Gemini AI (Scientific Analysis)"
            }
        }
        
        print("[API] Single call complete - weather + analysis included!")
        return jsonify(response)
        
    except Exception as e:
        print(f"[API] Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/weather', methods=['POST'])
def get_weather():
    """
    Get real-time weather data AND farming advice in ONE SINGLE API CALL.
    Input: { "state": "Punjab", "farm_data": {...} }
    """
    try:
        data = request.json
        location = data.get('state', 'Punjab')
        farm_data = data.get('farm_data', {})
        
        print(f"[Weather API] Getting weather + advice in SINGLE call for: {location}")
        
        # SINGLE API CALL - gets both weather AND advice
        result = weather_service.get_complete_weather(location, farm_data)
        
        return jsonify(result)
        
    except Exception as e:
        print(f"[Weather API] Error: {e}")
        return jsonify({"error": str(e)}), 500

# =============================================================================
# FARMI CHATBOT ENDPOINTS
# =============================================================================

@app.route('/api/chat', methods=['POST'])
def chat():
    """
    Handle Farmi chatbot messages.
    Input: { "message": "user message", "user_name": "...", "context": {...} }
    """
    global last_analysis
    try:
        data = request.json
        user_message = data.get('message', '')
        user_name = data.get('user_name', None)  # Get user name from frontend
        language = data.get('language', 'en')  # Get language preference
        context = data.get('context', {})
        
        print(f"[Farmi] User ({user_name or 'Anonymous'}) [Lang: {language}]: {user_message[:50]}...")
        
        # Update Farmi's context if provided
        if context:
            farmi_bot.set_context(
                user_input=context.get('user_input'),
                ml_predictions=context.get('ml_predictions'),
                weather=context.get('weather'),
                llm_explanation=context.get('llm_explanation'),
                user_name=user_name,
                language=language
            )
        elif last_analysis:
            # Use stored analysis context
            farmi_bot.set_context(
                user_input=last_analysis.get('user_input'),
                ml_predictions=last_analysis.get('ml_predictions'),
                weather=last_analysis.get('weather'),
                llm_explanation=last_analysis.get('llm_explanation'),
                user_name=user_name,
                language=language
            )
        else:
            # Just set the user name and language even without analysis
            farmi_bot.set_context(user_name=user_name, language=language)
        
        # Get Farmi's response
        result = farmi_bot.chat(user_message)
        
        print(f"[Farmi] Response: {result['response'][:50]}...")
        
        return jsonify(result)
        
    except Exception as e:
        print(f"[Farmi] Error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "response": "Sorry, I'm having trouble responding right now. Please try again!",
            "has_context": False,
            "source": "Farmi (Error)"
        })

@app.route('/api/chat/actions', methods=['GET'])
def get_chat_actions():
    """Get available quick action buttons for Farmi chatbot."""
    try:
        actions = farmi_bot.get_quick_actions()
        return jsonify({"actions": actions})
    except Exception as e:
        print(f"[Farmi] Actions Error: {e}")
        return jsonify({"actions": []})

@app.route('/api/chat/context', methods=['POST'])
def update_chat_context():
    """Update Farmi's context with latest analysis."""
    global last_analysis
    try:
        data = request.json
        
        # Store for future chat sessions
        last_analysis = {
            'user_input': data.get('user_input', {}),
            'ml_predictions': data.get('ml_predictions', {}),
            'weather': data.get('weather', {}),
            'llm_explanation': data.get('llm_explanation', {})
        }
        
        # Update Farmi
        farmi_bot.set_context(**last_analysis)
        
        return jsonify({"status": "context updated"})
        
    except Exception as e:
        print(f"[Farmi] Context Error: {e}")
        return jsonify({"error": str(e)}), 500

# Initialize models immediately so they are available for Gunicorn
init_models()

if __name__ == '__main__':
    app.run(debug=True, port=5000)

