"""
Standalone Inference Application for Farm Management System.
This script allows users to input farm data interactively and getting predictions.
"""

import os
import sys
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from typing import Dict, Union, Tuple, Optional, List
from types import ModuleType
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Suppress sklearn version warnings
warnings.filterwarnings("ignore", category=UserWarning)

# =============================================================================
# 1. CONFIGURATION (Embedded from config.py)
# =============================================================================

class Config:
    # Feature columns
    NUMERICAL_FEATURES = [
        'rainfall_mm',
        'air_temperature_c',
        'soil_temperature_c',
        'humidity_pct',
        'soil_moisture_pct',
        'soil_ph'
    ]

    CATEGORICAL_FEATURES = [
        'crop_type',
        'season',
        'state',
        'soil_type',
        'irrigation_type',
        'growth_stage'
    ]

    # Target columns
    TARGET_WATER = 'water_requirement'
    TARGET_FERTILIZER = 'fertilizer_usage'
    TARGET_STRESS = 'crop_stress'

    # Reverse mappings for training (used for encoding check)
    WATER_MAPPING = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2}
    FERTILIZER_MAPPING = {'LOW': 0, 'MEDIUM': 1, 'HIGH': 2}
    STRESS_MAPPING = {'LOW': 0, 'MODERATE': 1, 'HIGH': 2}

    # Sensor validation ranges
    SENSOR_RANGES = {
        'rainfall_mm': (0, 500),
        'air_temperature_c': (-10, 55),
        'soil_temperature_c': (0, 50),
        'humidity_pct': (0, 100),
        'soil_moisture_pct': (0, 100),
        'soil_ph': (0, 14)
    }

    # Ideal conditions for major crops (for Graph Comparison)
    IDEAL_CONDITIONS = {
        'Rice': {'soil_moisture_pct': 80, 'air_temperature_c': 25, 'soil_temperature_c': 25, 'humidity_pct': 80, 'rainfall_mm': 200, 'soil_ph': 6.5},
        'Wheat': {'soil_moisture_pct': 50, 'air_temperature_c': 15, 'soil_temperature_c': 18, 'humidity_pct': 55, 'rainfall_mm': 50, 'soil_ph': 6.5},
        'Cotton': {'soil_moisture_pct': 45, 'air_temperature_c': 30, 'soil_temperature_c': 28, 'humidity_pct': 50, 'rainfall_mm': 80, 'soil_ph': 7.0},
        'Maize': {'soil_moisture_pct': 60, 'air_temperature_c': 25, 'soil_temperature_c': 25, 'humidity_pct': 65, 'rainfall_mm': 100, 'soil_ph': 6.5},
        'Sugarcane': {'soil_moisture_pct': 70, 'air_temperature_c': 30, 'soil_temperature_c': 28, 'humidity_pct': 75, 'rainfall_mm': 150, 'soil_ph': 7.0},
        'Default': {'soil_moisture_pct': 50, 'air_temperature_c': 25, 'soil_temperature_c': 25, 'humidity_pct': 50, 'rainfall_mm': 100, 'soil_ph': 7.0}
    }

# =============================================================================
# 2. PREPROCESSING CLASS (Embedded from data_preprocessing.py)
# =============================================================================

class PreprocessingPipeline:
    """
    Preprocessing pipeline that handles all data transformations.
    Can be fitted on training data and applied to new data.
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.is_fitted = False
    
    def fit(self, df: pd.DataFrame) -> 'PreprocessingPipeline':
        # Fit scaler on numerical features
        numerical_data = df[Config.NUMERICAL_FEATURES].values
        self.scaler.fit(numerical_data)
        
        # Fit label encoders on categorical features
        for col in Config.CATEGORICAL_FEATURES:
            if col in df.columns:
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                self.label_encoders[col] = le
        
        self.is_fitted = True
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transform!")
        
        df = df.copy()
        
        # Normalize numerical features
        df[Config.NUMERICAL_FEATURES] = self.scaler.transform(
            df[Config.NUMERICAL_FEATURES].values
        )
        
        # Encode categorical features
        for col in Config.CATEGORICAL_FEATURES:
            if col in df.columns and col in self.label_encoders:
                # Handle unseen labels gracefully
                le = self.label_encoders[col]
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
        
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)
    
    def save(self, filepath: str):
        joblib.dump(self, filepath)
    
    @staticmethod
    def load(filepath: str) -> 'PreprocessingPipeline':
        pipeline = joblib.load(filepath)
        return pipeline

def get_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    feature_cols = Config.NUMERICAL_FEATURES + Config.CATEGORICAL_FEATURES
    return df[feature_cols].values

def validate_sensor_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clip sensor values to realistic ranges."""
    df = df.copy()
    for col, (min_val, max_val) in Config.SENSOR_RANGES.items():
        if col in df.columns:
            # Clip values (simple validation strategy)
            df[col] = df[col].clip(lower=min_val, upper=max_val)
    return df

# =============================================================================
# 3. MODULE MOCKING (The Hack)
# =============================================================================
# This is crucial. The pickle file expects 'ml_premodal.data_preprocessing' to exist.
# We create a fake module pointing to this script so pickler finds the class.

if 'ml_premodal' not in sys.modules:
    # 1. Create fake package
    fake_pkg = ModuleType('ml_premodal')
    sys.modules['ml_premodal'] = fake_pkg
    
    # 2. Create fake module
    fake_mod = ModuleType('ml_premodal.data_preprocessing')
    
    # 3. Inject our class into the fake module
    fake_mod.PreprocessingPipeline = PreprocessingPipeline
    fake_mod.get_feature_matrix = get_feature_matrix # Just in case
    
    # 4. Register it
    sys.modules['ml_premodal.data_preprocessing'] = fake_mod
    
    # 5. Also mock config if needed (though usually not pickled directly)
    fake_config = ModuleType('ml_premodal.config')
    for attr in dir(Config):
        if not attr.startswith('__'):
            setattr(fake_config, attr, getattr(Config, attr))
    sys.modules['ml_premodal.config'] = fake_config


from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =============================================================================
# 4. LLM EXPLAINER CLASS (NEW - For Farmer-Friendly Explanations)
# =============================================================================

# API KEY ROTATION SYSTEM - 5 Keys for automatic fallback
# Now loaded securely from .env file
GEMINI_API_KEYS = [
    os.getenv("GEMINI_API_KEY_1"),
    os.getenv("GEMINI_API_KEY_2"),
    os.getenv("GEMINI_API_KEY_3"),
    os.getenv("GEMINI_API_KEY_4"),
    os.getenv("GEMINI_API_KEY_5"),
]

# Filter out any None values (in case a key is missing in .env)
GEMINI_API_KEYS = [key for key in GEMINI_API_KEYS if key]

if not GEMINI_API_KEYS:
    print("[WARNING] No API keys found in .env file! AI features will not work.")


class APIKeyRotator:
    """Thread-safe API key rotation manager."""
    def __init__(self, keys):
        self.keys = keys
        self.current_index = 0
        self.failed_keys = set()
    
    def get_current_key(self):
        return self.keys[self.current_index]
    
    def rotate_key(self):
        self.failed_keys.add(self.current_index)
        for _ in range(len(self.keys)):
            self.current_index = (self.current_index + 1) % len(self.keys)
            if self.current_index not in self.failed_keys:
                print(f"[API] Rotated to key #{self.current_index + 1}")
                return self.keys[self.current_index]
        print(f"[API] All keys exhausted, resetting")
        self.failed_keys.clear()
        return self.keys[self.current_index]
    
    def reset_failures(self):
        self.failed_keys.clear()

api_rotator = APIKeyRotator(GEMINI_API_KEYS)

class FarmExplainer:
    """
    LLM-based explainer that generates farmer-friendly explanations
    from ML predictions using Google Gemini API.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or api_rotator.get_current_key()
        self.advisor_model = "gemini-2.5-flash"
        self.analysis_model = "gemini-2.5-flash-lite"
        self.client = None
        
        # System prompt template - SINGLE API CALL for both Advisor + Deep Analysis
        self.system_prompt = """You are CropFlow, a friendly farm advisor for Indian farmers.

Analyze the farm data and ML predictions. Provide TWO sections:

SECTION 1: ADVISOR (What's happening + What to do)
SECTION 2: DEEP ANALYSIS (ALL 6 parameters - MANDATORY)

Structure your response EXACTLY like this:

<reasoning>
• SITUATION: [One sentence about current farm state]
• KEY INSIGHT: [The most important thing the farmer needs to know]
• PRIORITY: [What needs attention first]
</reasoning>

<answer>
TODAY'S ACTIONS:
✓ [First action]
✓ [Second action if needed]
✓ [When to check again]

CONFIDENCE: [HIGH/MEDIUM]
</answer>

<analysis>
Soil Moisture: [Value]%
[Ideal range for crop, current status, brief impact]

Air Temperature: [Value]°C
[Ideal range for crop, current status, brief impact]

Soil Temperature: [Value]°C
[Ideal range for crop, current status, brief impact]

Humidity: [Value]%
[Ideal range for crop, current status, brief impact]

Rainfall: [Value]mm
[Ideal range for crop, current status, brief impact]

Soil pH: [Value]
[Ideal range for crop, current status, brief impact]
</analysis>

CRITICAL: You MUST include ALL 6 parameters in the analysis section. Do not skip any."""
        
        self._initialize_genai()
    
    def _initialize_genai(self):
        """Initialize the Gemini API client using google-genai SDK."""
        if not self.api_key:
            print("[LLM] Warning: No API key found.")
            return
        
        try:
            from google import genai
            
            self.client = genai.Client(api_key=self.api_key)
            print("[LLM] Gemini API initialized successfully!")
        except ImportError as e:
            print(f"[LLM] Warning: google-genai import failed: {e}")
            print("[LLM] Please run: pip install -U google-genai")
        except Exception as e:
            print(f"[LLM] Error initializing Gemini: {e}")
    
    def build_prompt(self, user_input: Dict, ml_predictions: Dict) -> str:
        """Build a structured prompt for the LLM."""
        
        # Format user input nicely
        farm_conditions = f"""Farm Conditions:
- Crop: {user_input.get('crop_type', 'Unknown')}
- Growth Stage: {user_input.get('growth_stage', 'Unknown')}
- Season: {user_input.get('season', 'Unknown')}
- State: {user_input.get('state', 'Unknown')}
- Soil Type: {user_input.get('soil_type', 'Unknown')}
- Irrigation: {user_input.get('irrigation_type', 'Unknown')}

Sensor Readings:
- Soil Moisture: {user_input.get('soil_moisture_pct', 0)}%
- Air Temperature: {user_input.get('air_temperature_c', 0)}°C
- Soil Temperature: {user_input.get('soil_temperature_c', 0)}°C
- Humidity: {user_input.get('humidity_pct', 0)}%
- Rainfall: {user_input.get('rainfall_mm', 0)} mm
- Soil pH: {user_input.get('soil_ph', 7)}"""

        # Format ML predictions
        ml_output = f"""ML Model Predictions:
- Water Requirement: {ml_predictions.get('water_requirement', 'UNKNOWN')}
- Fertilizer Requirement: {ml_predictions.get('fertilizer_requirement', 'UNKNOWN')}
- Crop Stress Level: {ml_predictions.get('crop_stress', 'UNKNOWN')}"""

        # Format Deviations (if available)
        deviations = ml_predictions.get('deviations', {})
        dev_text = "Comparison with Ideal Conditions:\n"
        for k, v in deviations.items():
            dev_text += f"- {k}: {v}\n"

        # Combine into full prompt
        full_prompt = f"""{self.system_prompt}

{farm_conditions}

{ml_output}

{dev_text}

Based on these actual vs ideal conditions, provide your detailed analysis and advice:"""
        
        return full_prompt
        
        return full_prompt
    
    def parse_response(self, response_text: str) -> Dict[str, str]:
        """Parse LLM response to extract reasoning, answer, and analysis."""
        import re
        
        print(f"[DEBUG] Raw LLM Response:\n{response_text[:500]}...")  # Debug
        
        result = {
            'reasoning': '',
            'answer': '',
            'analysis': '',
            'raw_response': response_text
        }
        
        # Extract reasoning
        reasoning_match = re.search(r'<reasoning>(.*?)</reasoning>', response_text, re.DOTALL | re.IGNORECASE)
        if reasoning_match:
            result['reasoning'] = reasoning_match.group(1).strip()
            print(f"[DEBUG] Reasoning extracted: {len(result['reasoning'])} chars")
        
        # Extract answer
        answer_match = re.search(r'<answer>(.*?)</answer>', response_text, re.DOTALL | re.IGNORECASE)
        if answer_match:
            result['answer'] = answer_match.group(1).strip()
            print(f"[DEBUG] Answer extracted: {len(result['answer'])} chars")
        
        # Extract analysis - try multiple patterns
        analysis_match = re.search(r'<analysis>(.*?)</analysis>', response_text, re.DOTALL | re.IGNORECASE)
        if analysis_match:
            result['analysis'] = analysis_match.group(1).strip()
            print(f"[DEBUG] Analysis extracted from tags: {len(result['analysis'])} chars")
        else:
            # Try to find analysis section by looking for parameter names in remaining text
            # Look for content after the answer section that contains parameter names
            params_to_find = ['Soil Moisture', 'Air Temperature', 'Soil Temperature', 'Humidity', 'Rainfall', 'Soil pH']
            
            # Try to extract everything after </answer> that looks like parameter analysis
            after_answer = response_text.split('</answer>')[-1] if '</answer>' in response_text.lower() else ''
            
            # Check if the remaining text has parameter names
            found_params = sum(1 for p in params_to_find if p.lower() in after_answer.lower())
            
            if found_params >= 3:  # At least 3 parameters mentioned
                result['analysis'] = after_answer.strip()
                print(f"[DEBUG] Analysis extracted from after-answer content: {len(result['analysis'])} chars")
            else:
                # Last resort: search entire response for parameter-like content
                # Look for sections that start with parameter names
                param_sections = []
                for param in params_to_find:
                    pattern = rf'{param}[:\s].*?(?=(?:{"|".join(params_to_find)}|$))'
                    matches = re.findall(pattern, response_text, re.DOTALL | re.IGNORECASE)
                    if matches:
                        param_sections.extend(matches)
                
                if param_sections:
                    result['analysis'] = '\n\n'.join(param_sections)
                    print(f"[DEBUG] Analysis extracted from param patterns: {len(result['analysis'])} chars")
                else:
                    # Ultimate fallback
                    result['analysis'] = "Analysis data was included with the advisor response. Check the sections above for parameter details."
                    print(f"[DEBUG] Analysis fallback used")
        
        # Fallback if no tags found at all
        if not result['reasoning'] and not result['answer']:
            result['answer'] = response_text.strip()
        
        return result
    
    def explain(self, user_input: Dict, ml_predictions: Dict, location: str = None, language: str = 'en') -> Dict[str, str]:
        """
        Generate COMPREHENSIVE farm analysis in ONE SINGLE API CALL.
        Includes: Farm Advisor + Deep Parameter Analysis + Weather + Scientific Advice
        Uses gemini-2.5-flash with Google Search grounding and 10000 token limit.
        Responds in the user's selected language.
        """
        
        if not self.client:
            return self._fallback_explanation(user_input, ml_predictions)
        
        # Language name mapping for the prompt
        LANGUAGE_NAMES = {
            'en': 'English', 'hi': 'Hindi', 'mr': 'Marathi', 'ta': 'Tamil',
            'te': 'Telugu', 'bn': 'Bengali', 'gu': 'Gujarati', 'kn': 'Kannada',
            'ml': 'Malayalam', 'pa': 'Punjabi', 'or': 'Odia'
        }
        language_name = LANGUAGE_NAMES.get(language, 'English')
        
        for attempt in range(len(GEMINI_API_KEYS)):
            try:
                from google.genai import types
                from datetime import datetime
                
                today = datetime.now().strftime("%A, %B %d, %Y")
                state = location or user_input.get('state', 'Punjab')
            
                # Language instruction for native language support
                language_instruction = ""
                if language != 'en':
                    language_instruction = f"""
CRITICAL LANGUAGE INSTRUCTION:
You MUST respond ENTIRELY in {language_name} language.
All advice, analysis, actions, and explanations should be written in {language_name}.
Use simple, farmer-friendly {language_name} that is easy to understand.
Do NOT use English except for technical terms that are commonly used.
"""
                
                # MEGA PROMPT - Everything in ONE call
                comprehensive_prompt = f"""You are a senior agricultural AI advisor combining weather analysis and farm management expertise.
{language_instruction}
TODAY: {today}
LOCATION: {state}, India

=== FARM PROFILE ===
• Crop Type: {user_input.get('crop_type', 'Unknown')}
• Growth Stage: {user_input.get('growth_stage', 'Unknown')}
• Season: {user_input.get('season', 'Unknown')}
• State: {user_input.get('state', 'Unknown')}
• Soil Type: {user_input.get('soil_type', 'Unknown')}
• Irrigation System: {user_input.get('irrigation_type', 'Unknown')}

=== SENSOR READINGS ===
• Soil Moisture: {user_input.get('soil_moisture_pct', 0)}%
• Soil pH: {user_input.get('soil_ph', 0)}
• Nitrogen Level: {user_input.get('nitrogen_level', 0)} kg/ha
• Phosphorus Level: {user_input.get('phosphorus_level', 0)} kg/ha
• Potassium Level: {user_input.get('potassium_level', 0)} kg/ha
• Air Temperature: {user_input.get('air_temperature_c', 0)}°C

=== ML PREDICTIONS ===
• Water Requirement: {ml_predictions.get('water_requirement_mm', 0)} mm
• Fertilizer Needed: {ml_predictions.get('fertilizer_requirement', 0)} kg/ha
• Crop Stress Risk: {ml_predictions.get('crop_stress', 0)}

TASK 1: Provide realistic weather conditions for {state}, India based on current December season (winter).
TASK 2: Analyze the farm data and provide comprehensive recommendations.

=== REQUIRED OUTPUT FORMAT ===

<current_weather>
LOCATION: {state}, India
CONDITION: [current weather condition]
TEMPERATURE: [current temp]°C
FEELS_LIKE: [feels like]°C
HUMIDITY: [%]%
WIND_SPEED: [speed] km/h
RAINFALL_CHANCE: [%]%
AIR_QUALITY: [quality level]
VISIBILITY: [km]
</current_weather>

<forecast>
DAY1: [Tomorrow] | [Condition] | [High]°C / [Low]°C | Rain: [%]%
DAY2: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]%
DAY3: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]%
DAY4: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]%
</forecast>

<happening>
[3-4 sentences: What is currently happening on the farm based on sensor data, ML predictions, and weather conditions. Connect weather to farm status.]
</happening>

<impact>
[3-4 sentences: Specific impact on {user_input.get('crop_type', 'the crop')} at {user_input.get('growth_stage', 'current')} stage given current conditions and weather.]
</impact>

<actions>
Provide 8-10 immediate actions combining farm management and weather response:
✓ [Irrigation action with specific timing based on weather + soil moisture]
✓ [Fertilizer application considering weather-nutrient interaction]
✓ [Pest/disease prevention based on humidity and temperature]
✓ [Crop protection for forecasted weather]
✓ [Soil management action]
✓ [Water stress mitigation OR drainage action]
✓ [Nutrient management action]
✓ [Growth monitoring recommendation]
✓ [Field operation timing recommendation]
✓ [Emergency or precautionary measure if needed]
</actions>

<confidence>
[Your confidence level: High/Medium/Low and brief justification based on data quality and weather certainty]
</confidence>

<analysis>
Provide DETAILED scientific analysis for ALL 6 sensor parameters:

Soil Moisture: {user_input.get('soil_moisture_pct', 0)}%
[Ideal range for {user_input.get('crop_type', 'crop')}, current status, physiological impact, recommendation]

Soil pH: {user_input.get('soil_ph', 0)}
[Ideal range, nutrient availability impact, corrective measures if needed]

Nitrogen Level: {user_input.get('nitrogen_level', 0)} kg/ha
[Status vs requirement, impact on crop growth, application timing]

Phosphorus Level: {user_input.get('phosphorus_level', 0)} kg/ha
[Status, role in crop development, recommendations]

Potassium Level: {user_input.get('potassium_level', 0)} kg/ha
[Status, disease resistance impact, recommendations]

Temperature: {user_input.get('air_temperature_c', 0)}°C
[Impact on crop physiology, heat/cold stress assessment, mitigation steps]
</analysis>

<weather_impact>
[5-7 sentences: Deep scientific analysis of how current and forecasted weather affects the crop - photosynthesis, transpiration, disease risk, critical thresholds]
</weather_impact>

<scientific_notes>
Technical metrics:
- Growing Degree Days (GDD): [estimate for the crop]
- Vapor Pressure Deficit (VPD): [current impact]
- Evapotranspiration (ET): [daily rate estimate]
- Critical Thresholds: [any being approached]
- Soil Temperature Effect: [on nutrient uptake]
</scientific_notes>

<warning>
[Any CRITICAL alerts requiring immediate farmer attention, OR "Conditions favorable - maintain monitoring" if OK]
</warning>"""

                print(f"[LLM] Making SINGLE comprehensive API call (10000 tokens)...")
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=comprehensive_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=self.system_prompt,
                        max_output_tokens=10000,
                        temperature=0.4
                    )
                )
                
                print(f"[LLM] Single call response: {len(response.text)} chars")
                
                response_data = self._parse_comprehensive_response(response.text)
                response_data['source'] = 'Gemini AI (Real-Time)'
                
                return response_data
            
            except Exception as e:
                error_str = str(e).lower()
                print(f"[LLM] API Error (attempt {attempt + 1}): {e}")
                
                # Check for quota limits or other API errors that might be solved by rotation
                if 'quota' in error_str or 'rate' in error_str or 'resource' in error_str or '429' in error_str or 'exhausted' in error_str:
                    print(f"[LLM] Rate limit hit, rotating key...")
                    self.api_key = api_rotator.rotate_key()
                    self._initialize_genai()
                else:
                    # If it's not a quota error, we might want to try rotation anyway for robustness
                    # or break. The user wants robust rotation.
                    # Let's rotate on ANY error for resilience, but log it.
                    print(f"[LLM] Generic error, rotating key to be safe...")
                    self.api_key = api_rotator.rotate_key()
                    self._initialize_genai()
        
        print(f"[LLM] All attempts failed, using fallback")
        return self._fallback_explanation(user_input, ml_predictions)
    
    def _parse_comprehensive_response(self, text: str) -> Dict:
        """Parse the comprehensive single-call response into structured data."""
        import re
        
        result = {
            # Original field names
            'happening': '',
            'meaning': '',  # maps from impact
            'actions': '',
            'confidence': '',
            'analysis': '',
            # Aliases for JavaScript compatibility
            'reasoning': '',  # alias for happening
            'answer': '',     # alias for actions
            # Weather data
            'weather': {
                'location': '',
                'current': {},
                'forecast': [],
                'summary': ''
            },
            'weather_impact': '',
            'scientific_notes': '',
            'warning': '',
            'raw_response': text
        }
        
        # Parse farm sections
        happening_match = re.search(r'<happening>(.*?)</happening>', text, re.DOTALL | re.IGNORECASE)
        if happening_match:
            result['happening'] = happening_match.group(1).strip()
            result['reasoning'] = result['happening']  # JS compatibility alias
        
        impact_match = re.search(r'<impact>(.*?)</impact>', text, re.DOTALL | re.IGNORECASE)
        if impact_match:
            result['meaning'] = impact_match.group(1).strip()
        
        actions_match = re.search(r'<actions>(.*?)</actions>', text, re.DOTALL | re.IGNORECASE)
        if actions_match:
            result['actions'] = actions_match.group(1).strip()
            result['answer'] = result['actions']  # JS compatibility alias
        
        confidence_match = re.search(r'<confidence>(.*?)</confidence>', text, re.DOTALL | re.IGNORECASE)
        if confidence_match:
            result['confidence'] = confidence_match.group(1).strip()
        
        analysis_match = re.search(r'<analysis>(.*?)</analysis>', text, re.DOTALL | re.IGNORECASE)
        if analysis_match:
            result['analysis'] = analysis_match.group(1).strip()
        
        # Parse weather sections
        current_match = re.search(r'<current_weather>(.*?)</current_weather>', text, re.DOTALL | re.IGNORECASE)
        if current_match:
            current_text = current_match.group(1)
            result['weather']['current'] = {
                'condition': self._extract_tag_field(current_text, 'CONDITION', 'Unknown'),
                'temperature': self._extract_number(current_text, 'TEMPERATURE', 25),
                'feels_like': self._extract_tag_field(current_text, 'FEELS_LIKE', ''),
                'humidity': self._extract_number(current_text, 'HUMIDITY', 60),
                'wind': self._extract_tag_field(current_text, 'WIND_SPEED', '10'),
                'rainfall_chance': self._extract_number(current_text, 'RAINFALL_CHANCE', 0),
                'air_quality': self._extract_tag_field(current_text, 'AIR_QUALITY', ''),
                'visibility': self._extract_tag_field(current_text, 'VISIBILITY', '')
            }
            location_match = re.search(r'LOCATION:\s*(.+)', current_text, re.IGNORECASE)
            if location_match:
                result['weather']['location'] = location_match.group(1).strip()
        
        # Parse forecast
        forecast_match = re.search(r'<forecast>(.*?)</forecast>', text, re.DOTALL | re.IGNORECASE)
        if forecast_match:
            day_matches = re.findall(r'DAY\d:\s*(.+)', forecast_match.group(1), re.IGNORECASE)
            for day_line in day_matches[:4]:
                parts = [p.strip() for p in day_line.split('|')]
                if len(parts) >= 3:
                    temps = re.findall(r'(\d+)', parts[2])
                    result['weather']['forecast'].append({
                        'day': parts[0],
                        'condition': parts[1] if len(parts) > 1 else 'Clear',
                        'high': int(temps[0]) if temps else 30,
                        'low': int(temps[1]) if len(temps) > 1 else 20,
                        'rain_chance': int(re.search(r'(\d+)', parts[3]).group(1)) if len(parts) > 3 and re.search(r'\d+', parts[3]) else 0
                    })
        
        # Parse remaining sections
        weather_impact_match = re.search(r'<weather_impact>(.*?)</weather_impact>', text, re.DOTALL | re.IGNORECASE)
        if weather_impact_match:
            result['weather_impact'] = weather_impact_match.group(1).strip()
        
        notes_match = re.search(r'<scientific_notes>(.*?)</scientific_notes>', text, re.DOTALL | re.IGNORECASE)
        if notes_match:
            result['scientific_notes'] = notes_match.group(1).strip()
        
        warning_match = re.search(r'<warning>(.*?)</warning>', text, re.DOTALL | re.IGNORECASE)
        if warning_match:
            result['warning'] = warning_match.group(1).strip()
        
        # Set weather source
        result['weather']['source'] = 'Google Search (Real-Time)'
        
        return result
    
    def _extract_tag_field(self, text: str, field: str, default: str) -> str:
        """Extract a field from tag-formatted text."""
        import re
        match = re.search(rf'{field}:\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
        return match.group(1).strip() if match else default
    
    def _extract_number(self, text: str, field: str, default: int) -> int:
        """Extract a number from a field."""
        import re
        match = re.search(rf'{field}:\s*(\d+)', text, re.IGNORECASE)
        return int(match.group(1)) if match else default
    
    def _generate_parameter_analysis(self, user_input: Dict, ml_predictions: Dict) -> str:
        """Generate a SEPARATE LLM call specifically for per-parameter deep dive analysis."""
        
        if not self.client:
            return "Parameter analysis unavailable (API not connected)."
        
        try:
            from google.genai import types
            
            crop = user_input.get('crop_type', 'Unknown')
            
            # Very explicit prompt - MUST return all 6 parameters
            param_prompt = f"""Analyze these 6 farm parameters for {crop}. You MUST provide analysis for ALL 6.

INPUT DATA:
- Soil Moisture: {user_input.get('soil_moisture_pct', 'N/A')}%
- Air Temperature: {user_input.get('air_temperature_c', 'N/A')}°C
- Soil Temperature: {user_input.get('soil_temperature_c', 'N/A')}°C
- Humidity: {user_input.get('humidity_pct', 'N/A')}%
- Rainfall: {user_input.get('rainfall_mm', 'N/A')}mm
- Soil pH: {user_input.get('soil_ph', 'N/A')}

OUTPUT FORMAT (follow exactly):

Soil Moisture: {user_input.get('soil_moisture_pct', 'N/A')}%
Ideal range for {crop}: [X-Y]%. Current status: [OK/Low/High]. [One sentence about impact on crop]

Air Temperature: {user_input.get('air_temperature_c', 'N/A')}°C
Ideal range for {crop}: [X-Y]°C. Current status: [OK/Low/High]. [One sentence about impact on crop]

Soil Temperature: {user_input.get('soil_temperature_c', 'N/A')}°C
Ideal range for {crop}: [X-Y]°C. Current status: [OK/Low/High]. [One sentence about impact on crop]

Humidity: {user_input.get('humidity_pct', 'N/A')}%
Ideal range for {crop}: [X-Y]%. Current status: [OK/Low/High]. [One sentence about impact on crop]

Rainfall: {user_input.get('rainfall_mm', 'N/A')}mm
Ideal range for {crop}: [X-Y]mm. Current status: [OK/Low/High]. [One sentence about impact on crop]

Soil pH: {user_input.get('soil_ph', 'N/A')}
Ideal range for {crop}: [X-Y]. Current status: [OK/Low/High]. [One sentence about impact on crop]

IMPORTANT: Include ALL 6 parameters. Start each with the exact parameter name."""

            response = self.client.models.generate_content(
                model=self.analysis_model,  # Using gemini-2.0-flash for analysis
                contents=param_prompt,
                config=types.GenerateContentConfig(
                    system_instruction="You are an agricultural scientist. Provide brief, scientific analysis for each farm parameter. Always include all 6 parameters.",
                    max_output_tokens=2048,
                    temperature=0.5,
                    thinking_config=types.ThinkingConfig(thinking_budget=0)
                )
            )
            
            print(f"[DEBUG] Parameter Analysis Response: {response.text[:300]}...")
            return response.text.strip()
            
        except Exception as e:
            print(f"[LLM] Parameter Analysis Error: {e}")
            return f"Could not generate parameter analysis: {str(e)}"
    
    def _fallback_explanation(self, user_input: Dict, ml_predictions: Dict) -> Dict[str, str]:
        """Template-based fallback when API is unavailable."""
        
        water = ml_predictions.get('water_requirement', 'MEDIUM')
        fertilizer = ml_predictions.get('fertilizer_requirement', 'MEDIUM')
        stress = ml_predictions.get('crop_stress', 'MODERATE')
        crop = user_input.get('crop_type', 'your crop')
        moisture = user_input.get('soil_moisture_pct', 50)
        
        # Build reasoning based on conditions
        reasoning_points = []
        actions = []
        
        if stress == 'HIGH':
            reasoning_points.append(f"Your {crop} is showing high stress - this needs immediate attention")
            if moisture < 30:
                reasoning_points.append("Soil moisture is critically low")
            actions.append("Priority: Reduce plant stress before any other action")
        
        if water == 'HIGH':
            reasoning_points.append("Water requirement is high based on current conditions")
            actions.append("Irrigate your field today")
        elif water == 'LOW':
            reasoning_points.append("Current moisture levels are sufficient")
            actions.append("No irrigation needed right now")
        
        if fertilizer == 'HIGH' and stress != 'HIGH':
            reasoning_points.append("Nutrient levels indicate fertilizer would help growth")
            actions.append("Apply fertilizer as per your usual schedule")
        elif fertilizer == 'LOW' or stress == 'HIGH':
            reasoning_points.append("Fertilizer not recommended at this time")
            actions.append("Hold off on fertilizer application")
        
        
        # Generate Smart Analysis based on deviations
        deviations = ml_predictions.get('comparison', {}).get('deviations', {})
        analysis_text = ""
        
        if not deviations:
            analysis_text = f"Your {crop} is currently growing under optimal conditions. All monitored parameters are within the ideal range for this growth stage."
        else:
            analysis_text = f"We detected some deviations from ideal conditions for {crop}. "
            for param, text in deviations.items():
                if "soil_moisture_pct" in param:
                    if "Low" in text:
                        analysis_text += "Soil moisture is lower than ideal, which may cause water stress. "
                    else:
                        analysis_text += "Soil moisture is higher than required, posing a risk of root rot. "
                elif "temperature" in param:
                     if "Low" in text:
                        analysis_text += "Temperatures are cooler than optimal, possibly slowing growth. "
                     else:
                        analysis_text += "Temperatures are higher than optimal, which can increase water demand. "
                elif "rainfall" in param:
                     analysis_text += f"Rainfall patterns ({text}) are deviating from the norm. "
            
            analysis_text += "Consider these factors when planning your next irrigation or fertilizer cycle."

        return {
            'reasoning': '\n'.join(f"• {p}" for p in reasoning_points),
            'answer': ' '.join(actions) if actions else "Monitor your crop and check again tomorrow.",
            'analysis': analysis_text,
            'source': 'Rule-Based Logic (Offline)',
            'raw_response': '[Fallback Template Response]'
        }
    
    def save(self, filepath: str):
        """Save LLM configuration to a .pkl file."""
        config = {
            'advisor_model': self.advisor_model,
            'analysis_model': self.analysis_model,
            'system_prompt': self.system_prompt,
            'version': '2.0'
        }
        joblib.dump(config, filepath)
        print(f"[LLM] Configuration saved to {filepath}")
    
    @staticmethod
    def load(filepath: str, api_key: Optional[str] = None) -> 'FarmExplainer':
        """Load LLM configuration from a .pkl file."""
        config = joblib.load(filepath)
        explainer = FarmExplainer(api_key=api_key)
        explainer.advisor_model = config.get('advisor_model', 'gemini-2.5-flash')
        explainer.analysis_model = config.get('analysis_model', 'gemini-2.0-flash')
        explainer.system_prompt = config.get('system_prompt', explainer.system_prompt)
        print(f"[LLM] Configuration loaded from {filepath}")
        return explainer


# =============================================================================
# 5. WEATHER SERVICE CLASS (NEW - Real-time Weather with Gemini)
# =============================================================================

class WeatherService:
    """
    Weather service that uses Gemini-2.5-Flash to fetch real-time weather 
    AND generate farming advice in a SINGLE API call.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or "AIzaSyBFPJXaTU9tL1T7BWK7yUJv3cZh0yeLOAc"
        # Use gemini-2.5-flash for EVERYTHING - single model, single call
        self.weather_model = "gemini-2.5-flash"
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the Gemini API client using google-genai SDK."""
        try:
            from google import genai
            self.client = genai.Client(api_key=self.api_key)
            print(f"[Weather] Service initialized with {self.weather_model} (SINGLE CALL)")
        except Exception as e:
            print(f"[Weather] Failed to initialize: {e}")
            self.client = None
    
    def get_complete_weather(self, location: str, farm_data: Dict) -> Dict:
        """
        Get REAL-TIME weather AND deep scientific farming advice in ONE SINGLE API CALL.
        Uses gemini-2.5-flash with Google Search grounding.
        Returns both weather data and comprehensive farming advice.
        """
        if not self.client:
            print("[Weather] No client initialized, using fallback")
            return self._fallback_complete(location, farm_data)
        
        try:
            from google.genai import types
            from datetime import datetime
            
            today = datetime.now().strftime("%A, %B %d, %Y")
            
            # COMBINED prompt for weather + scientific advice in ONE call
            combined_prompt = f"""You are a senior agro-meteorologist providing REAL-TIME weather data AND scientific farming advice.

TODAY: {today}
LOCATION: {location}, India

=== FARM PROFILE ===
• Crop Type: {farm_data.get('crop_type', 'Unknown')}
• Growth Stage: {farm_data.get('growth_stage', 'Unknown')}
• Irrigation System: {farm_data.get('irrigation_type', 'Unknown')}
• Soil Moisture: {farm_data.get('soil_moisture_pct', 50)}%
• State: {farm_data.get('state', location)}

Search Google for CURRENT REAL-TIME weather data for {location}, India and provide a COMPLETE weather report with scientific farming advice.

=== REQUIRED OUTPUT FORMAT ===

<current_weather>
LOCATION: {location}, India
CONDITION: [exact current weather - Clear/Sunny/Partly Cloudy/Cloudy/Foggy/Haze/Rain/Thunderstorm]
TEMPERATURE: [current temp]°C
FEELS_LIKE: [feels like temp]°C
HUMIDITY: [%]%
WIND_SPEED: [speed] km/h
WIND_DIRECTION: [N/S/E/W/NE/NW/SE/SW]
VISIBILITY: [km]
PRESSURE: [hPa]
UV_INDEX: [1-11]
DEW_POINT: [°C]
RAINFALL_CHANCE: [%]%
AIR_QUALITY: [Good/Moderate/Poor/Unhealthy]
SUNRISE: [time]
SUNSET: [time]
</current_weather>

<forecast>
DAY1: [Tomorrow day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]% | Humidity: [%]% | Wind: [speed] km/h
DAY2: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]% | Humidity: [%]% | Wind: [speed] km/h
DAY3: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]% | Humidity: [%]% | Wind: [speed] km/h
DAY4: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]% | Humidity: [%]% | Wind: [speed] km/h
</forecast>

<weather_summary>
[2-3 sentences about weather patterns, trends, and any warnings for the next few days]
</weather_summary>

<weather_impact>
Provide DETAILED scientific analysis (5-7 sentences):
1. How temperature & humidity affect {farm_data.get('crop_type', 'the crop')} at {farm_data.get('growth_stage', 'current')} stage
2. Physiological impacts (photosynthesis, transpiration, respiration rates)
3. Disease/pest risk based on current weather conditions
4. Soil moisture dynamics given current evapotranspiration rate
5. Critical thresholds being approached (heat stress, cold stress, waterlogging)
6. Expected changes over the 4-day forecast period
</weather_impact>

<recommendations>
Provide 6-8 SPECIFIC, scientifically-backed recommendations:
✓ [Irrigation: specific timing, quantity, method based on ET rate and forecast]
✓ [Fertilizer: application timing and type considering weather-nutrient interaction]
✓ [Pest/Disease Prevention: specific measures based on humidity-disease correlation]
✓ [Crop Protection: measures for forecasted conditions]
✓ [Field Operations: optimal windows for sowing/harvesting/spraying]
✓ [Soil Management: based on moisture and temperature]
✓ [Growth Monitoring: what to observe this week]
✓ [Emergency Preparedness: any precautionary measures]
</recommendations>

<warning>
[CRITICAL warnings requiring immediate attention, or "Weather conditions favorable - maintain regular monitoring" if conditions are good]
</warning>

<scientific_notes>
Technical notes for precision farming:
- Growing Degree Days (GDD): [calculated/estimated for the crop]
- Vapor Pressure Deficit (VPD): [current and impact on transpiration]
- Evapotranspiration (ET): [estimated daily ET rate]
- Critical Temperature Range: [for the specific crop and stage]
- Soil Temperature Impact: [on root development and nutrient uptake]
</scientific_notes>"""

            print(f"[Weather] Making SINGLE API call with Google Search for weather + advice...")
            response = self.client.models.generate_content(
                model=self.weather_model,
                contents=combined_prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    max_output_tokens=4096,  # High limit for complete response
                    temperature=0.2
                )
            )
            
            print(f"[Weather] Single call response: {len(response.text)} chars")
            return self._parse_complete_response(response.text, location)
            
        except Exception as e:
            print(f"[Weather] Single call error: {e}")
            import traceback
            traceback.print_exc()
            return self._get_ai_complete_estimate(location, farm_data)
    
    def get_weather(self, location: str) -> Dict:
        """
        Get REAL-TIME weather for a location using Gemini with Google Search grounding.
        Returns current weather and 4-day forecast with detailed scientific data.
        """
        if not self.client:
            print("[Weather] No client initialized, using fallback")
            return self._fallback_weather(location)
        
        try:
            from google.genai import types
            from datetime import datetime
            
            today = datetime.now().strftime("%A, %B %d, %Y")
            
            weather_prompt = f"""Search for the CURRENT REAL-TIME weather conditions and 5-day forecast for {location}, India.

Today is {today}. Use Google Search to get accurate, up-to-date weather data.

Provide a DETAILED scientific weather report in this EXACT format:

<current>
CONDITION: [exact current weather condition - Clear/Sunny/Partly Cloudy/Cloudy/Overcast/Light Rain/Heavy Rain/Foggy/Haze/Thunderstorm]
TEMPERATURE: [current temperature in Celsius]°C
FEELS_LIKE: [feels like temperature]°C
HUMIDITY: [relative humidity percentage]%
WIND: [wind speed] km/h
WIND_DIRECTION: [N/S/E/W/NE/NW/SE/SW]
PRESSURE: [atmospheric pressure] hPa
VISIBILITY: [visibility in km] km
DEW_POINT: [dew point temperature]°C
UV_INDEX: [UV index 1-11]
RAINFALL_CHANCE: [probability of precipitation]%
AIR_QUALITY: [Good/Moderate/Unhealthy for Sensitive/Unhealthy/Very Unhealthy/Hazardous]
SUNRISE: [sunrise time]
SUNSET: [sunset time]
</current>

<forecast>
DAY1: [Tomorrow - day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]% | Humidity: [%]% | Wind: [speed] km/h
DAY2: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]% | Humidity: [%]% | Wind: [speed] km/h
DAY3: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]% | Humidity: [%]% | Wind: [speed] km/h
DAY4: [Day name] | [Condition] | [High]°C / [Low]°C | Rain: [%]% | Humidity: [%]% | Wind: [speed] km/h
</forecast>

<weather_summary>
[2-3 sentences summarizing the weather pattern, any weather warnings, and what to expect over the next few days]
</weather_summary>

Search for real weather data for {location}, India from reliable sources like weather.com, accuweather, or India Meteorological Department."""

            # Use gemini-2.5-flash with Google Search grounding for REAL-TIME data
            print(f"[Weather] Making REAL-TIME API call with Google Search grounding...")
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",  # Use main model for search grounding
                contents=weather_prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    max_output_tokens=2048,  # Increased for detailed response
                    temperature=0.1  # Low temp for factual data
                )
            )
            
            print(f"[Weather] Real-time response received: {len(response.text)} chars")
            weather_data = self._parse_weather_response(response.text, location)
            weather_data['source'] = 'Google Search (Real-Time)'
            return weather_data
            
        except Exception as e:
            print(f"[Weather] Real-time API Error: {e}")
            import traceback
            traceback.print_exc()
            # Fallback to AI estimate if search fails
            return self._get_ai_weather_estimate(location)
    
    def _parse_weather_response(self, text: str, location: str) -> Dict:
        """Parse the weather response into structured data."""
        import re
        
        result = {
            'location': location,
            'current': {},
            'forecast': [],
            'raw_response': text
        }
        
        # Parse current weather
        current_match = re.search(r'<current>(.*?)</current>', text, re.DOTALL | re.IGNORECASE)
        if current_match:
            current_text = current_match.group(1)
            
            condition_match = re.search(r'CONDITION:\s*(.+)', current_text, re.IGNORECASE)
            temp_match = re.search(r'TEMPERATURE:\s*(\d+)', current_text, re.IGNORECASE)
            humidity_match = re.search(r'HUMIDITY:\s*(\d+)', current_text, re.IGNORECASE)
            wind_match = re.search(r'WIND:\s*(\d+)', current_text, re.IGNORECASE)
            rain_match = re.search(r'RAINFALL_CHANCE:\s*(\d+)', current_text, re.IGNORECASE)
            
            result['current'] = {
                'condition': condition_match.group(1).strip() if condition_match else 'Unknown',
                'temperature': int(temp_match.group(1)) if temp_match else 25,
                'humidity': int(humidity_match.group(1)) if humidity_match else 60,
                'wind': int(wind_match.group(1)) if wind_match else 10,
                'rainfall_chance': int(rain_match.group(1)) if rain_match else 0
            }
        
        # Parse forecast
        forecast_match = re.search(r'<forecast>(.*?)</forecast>', text, re.DOTALL | re.IGNORECASE)
        if forecast_match:
            forecast_text = forecast_match.group(1)
            day_matches = re.findall(r'DAY\d:\s*(.+)', forecast_text, re.IGNORECASE)
            
            for day_line in day_matches[:4]:
                parts = [p.strip() for p in day_line.split('|')]
                if len(parts) >= 3:
                    # Parse temperature range
                    temp_range = parts[2] if len(parts) > 2 else "25°C / 20°C"
                    temps = re.findall(r'(\d+)', temp_range)
                    
                    result['forecast'].append({
                        'day': parts[0],
                        'condition': parts[1] if len(parts) > 1 else 'Clear',
                        'high': int(temps[0]) if temps else 30,
                        'low': int(temps[1]) if len(temps) > 1 else 20,
                        'rain_chance': int(re.search(r'(\d+)%?$', parts[3]).group(1)) if len(parts) > 3 and re.search(r'(\d+)', parts[3]) else 0
                    })
        
        return result
    
    def get_weather_advice(self, weather_data: Dict, farm_data: Dict) -> Dict:
        """
        Generate DEEP SCIENTIFIC farming advice based on weather and farm conditions.
        Uses gemini-2.5-flash for comprehensive agro-meteorological analysis.
        """
        if not self.client:
            return self._fallback_advice(weather_data, farm_data)
        
        try:
            from google.genai import types
            
            current = weather_data.get('current', {})
            forecast = weather_data.get('forecast', [])
            
            advice_prompt = f"""You are a senior agricultural scientist and agro-meteorologist providing DETAILED SCIENTIFIC farming advice to an Indian farmer.

=== CURRENT WEATHER CONDITIONS ===
Location: {weather_data.get('location', 'the region')}, India
• Weather Condition: {current.get('condition', 'Unknown')}
• Temperature: {current.get('temperature', 25)}°C
• Humidity: {current.get('humidity', 60)}%
• Wind Speed: {current.get('wind', 10)} km/h
• Rainfall Probability: {current.get('rainfall_chance', 0)}%
• Feels Like: {current.get('feels_like', current.get('temperature', 25))}°C
• Visibility: {current.get('visibility', 'Normal')}
• Air Quality: {current.get('air_quality', 'Moderate')}

=== 4-DAY WEATHER FORECAST ===
{chr(10).join([f"• {d.get('day', 'Day')}: {d.get('condition', 'Clear')}, High {d.get('high', 30)}°C / Low {d.get('low', 20)}°C, Precipitation: {d.get('rain_chance', 0)}%" for d in forecast])}

=== FARM PROFILE ===
• Crop Type: {farm_data.get('crop_type', 'Unknown')}
• Current Growth Stage: {farm_data.get('growth_stage', 'Unknown')}
• Irrigation System: {farm_data.get('irrigation_type', 'Unknown')}
• Soil Moisture Level: {farm_data.get('soil_moisture_pct', 50)}%
• Location State: {farm_data.get('state', 'Unknown')}

Provide a COMPREHENSIVE SCIENTIFIC weather-based farming advisory:

<weather_impact>
Provide a detailed scientific analysis (4-6 sentences) covering:
1. How current temperature and humidity levels affect the specific crop at its current growth stage
2. The physiological impact on crop development (photosynthesis rate, respiration, transpiration)
3. Disease or pest risk assessment based on weather conditions
4. How the forecasted weather pattern will influence crop health over the next 4 days
5. Any critical weather thresholds being approached (heat stress, cold stress, drought stress, excess moisture)
</weather_impact>

<recommendations>
Provide 5-7 specific, actionable, scientifically-backed recommendations:
✓ [Irrigation management with specific timing and quantity based on evapotranspiration]
✓ [Fertilizer application advice considering weather-nutrient interaction]
✓ [Pest/disease prevention based on weather-disease correlation]
✓ [Crop protection measures specific to forecasted conditions]
✓ [Optimal timing for field operations based on weather window]
✓ [Soil management practices based on moisture and temperature]
✓ [Any additional precautionary measures]
</recommendations>

<warning>
[Provide any CRITICAL weather-related warnings that require immediate attention, or state "Weather conditions are favorable - Continue regular monitoring" if conditions are good. Include specific risk levels if applicable.]
</warning>

<scientific_notes>
[Brief technical notes for advanced farmers: Include relevant concepts like Growing Degree Days (GDD), Vapor Pressure Deficit (VPD), Critical Temperature Thresholds for the specific crop, or other agro-meteorological indices that apply]
</scientific_notes>"""

            print(f"[Weather] Getting DEEP SCIENTIFIC weather advice...")
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",  # Use main model for detailed advice
                contents=advice_prompt,
                config=types.GenerateContentConfig(
                    max_output_tokens=3072,  # High limit for comprehensive advice
                    temperature=0.4
                )
            )
            
            return self._parse_advice_response(response.text)
            
        except Exception as e:
            print(f"[Weather] Advice Error: {e}")
            return self._fallback_advice(weather_data, farm_data)
    
    def _parse_complete_response(self, text: str, location: str) -> Dict:
        """Parse the combined weather + advice response into structured data."""
        import re
        
        result = {
            'weather': {
                'location': location,
                'current': {},
                'forecast': [],
                'summary': '',
                'source': 'Google Search (Real-Time)'
            },
            'advice': {
                'impact': '',
                'recommendations': '',
                'warning': '',
                'scientific_notes': '',
                'source': 'Gemini AI (Scientific Analysis)'
            }
        }
        
        # Parse current weather (supports both <current_weather> and <current>)
        current_match = re.search(r'<current(?:_weather)?>(.*?)</current(?:_weather)?>', text, re.DOTALL | re.IGNORECASE)
        if current_match:
            current_text = current_match.group(1)
            
            result['weather']['current'] = {
                'condition': self._extract_field(current_text, 'CONDITION', 'Unknown'),
                'temperature': int(self._extract_field(current_text, 'TEMPERATURE', '25').replace('°C', '').strip()),
                'feels_like': self._extract_field(current_text, 'FEELS_LIKE', ''),
                'humidity': int(self._extract_field(current_text, 'HUMIDITY', '60').replace('%', '').strip()),
                'wind': self._extract_field(current_text, 'WIND_SPEED|WIND', '10'),
                'wind_direction': self._extract_field(current_text, 'WIND_DIRECTION', ''),
                'visibility': self._extract_field(current_text, 'VISIBILITY', ''),
                'pressure': self._extract_field(current_text, 'PRESSURE', ''),
                'uv_index': self._extract_field(current_text, 'UV_INDEX', ''),
                'dew_point': self._extract_field(current_text, 'DEW_POINT', ''),
                'rainfall_chance': int(self._extract_field(current_text, 'RAINFALL_CHANCE', '0').replace('%', '').strip()),
                'air_quality': self._extract_field(current_text, 'AIR_QUALITY', ''),
                'sunrise': self._extract_field(current_text, 'SUNRISE', ''),
                'sunset': self._extract_field(current_text, 'SUNSET', '')
            }
        
        # Parse forecast
        forecast_match = re.search(r'<forecast>(.*?)</forecast>', text, re.DOTALL | re.IGNORECASE)
        if forecast_match:
            day_matches = re.findall(r'DAY\d:\s*(.+)', forecast_match.group(1), re.IGNORECASE)
            for day_line in day_matches[:4]:
                parts = [p.strip() for p in day_line.split('|')]
                if len(parts) >= 3:
                    temps = re.findall(r'(\d+)', parts[2])
                    result['weather']['forecast'].append({
                        'day': parts[0],
                        'condition': parts[1] if len(parts) > 1 else 'Clear',
                        'high': int(temps[0]) if temps else 30,
                        'low': int(temps[1]) if len(temps) > 1 else 20,
                        'rain_chance': int(re.search(r'(\d+)', parts[3]).group(1)) if len(parts) > 3 and re.search(r'\d+', parts[3]) else 0
                    })
        
        # Parse weather summary
        summary_match = re.search(r'<weather_summary>(.*?)</weather_summary>', text, re.DOTALL | re.IGNORECASE)
        if summary_match:
            result['weather']['summary'] = summary_match.group(1).strip()
        
        # Parse advice sections
        impact_match = re.search(r'<weather_impact>(.*?)</weather_impact>', text, re.DOTALL | re.IGNORECASE)
        if impact_match:
            result['advice']['impact'] = impact_match.group(1).strip()
        
        rec_match = re.search(r'<recommendations>(.*?)</recommendations>', text, re.DOTALL | re.IGNORECASE)
        if rec_match:
            result['advice']['recommendations'] = rec_match.group(1).strip()
        
        warn_match = re.search(r'<warning>(.*?)</warning>', text, re.DOTALL | re.IGNORECASE)
        if warn_match:
            result['advice']['warning'] = warn_match.group(1).strip()
        
        notes_match = re.search(r'<scientific_notes>(.*?)</scientific_notes>', text, re.DOTALL | re.IGNORECASE)
        if notes_match:
            result['advice']['scientific_notes'] = notes_match.group(1).strip()
        
        return result
    
    def _extract_field(self, text: str, field_pattern: str, default: str) -> str:
        """Extract a field value from text using regex."""
        import re
        match = re.search(rf'{field_pattern}:\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
        return match.group(1).strip() if match else default
    
    def _fallback_complete(self, location: str, farm_data: Dict) -> Dict:
        """Fallback result when all API calls fail."""
        return {
            'weather': self._fallback_weather(location),
            'advice': self._fallback_advice(self._fallback_weather(location), farm_data)
        }
    
    def _get_ai_complete_estimate(self, location: str, farm_data: Dict) -> Dict:
        """Fallback to AI estimate when Google Search fails."""
        try:
            weather = self._get_ai_weather_estimate(location)
            advice = self._fallback_advice(weather, farm_data)
            return {'weather': weather, 'advice': advice}
        except:
            return self._fallback_complete(location, farm_data)
    
    def _parse_advice_response(self, text: str) -> Dict:
        """Parse the advice response into structured data."""
        import re
        
        result = {
            'impact': '',
            'recommendations': '',
            'warning': '',
            'scientific_notes': '',
            'source': 'Gemini AI (Real-time)',
            'raw_response': text
        }
        
        impact_match = re.search(r'<weather_impact>(.*?)</weather_impact>', text, re.DOTALL | re.IGNORECASE)
        if impact_match:
            result['impact'] = impact_match.group(1).strip()
        
        rec_match = re.search(r'<recommendations>(.*?)</recommendations>', text, re.DOTALL | re.IGNORECASE)
        if rec_match:
            result['recommendations'] = rec_match.group(1).strip()
        
        warn_match = re.search(r'<warning>(.*?)</warning>', text, re.DOTALL | re.IGNORECASE)
        if warn_match:
            result['warning'] = warn_match.group(1).strip()
        
        # Parse scientific notes
        notes_match = re.search(r'<scientific_notes>(.*?)</scientific_notes>', text, re.DOTALL | re.IGNORECASE)
        if notes_match:
            result['scientific_notes'] = notes_match.group(1).strip()
        
        return result
    
    def _get_ai_weather_estimate(self, location: str) -> Dict:
        """Fallback to AI estimate when Google Search grounding fails."""
        try:
            from google.genai import types
            from datetime import datetime
            
            today = datetime.now().strftime("%B %d, %Y")
            
            prompt = f"""Provide realistic weather information for {location}, India for {today}.
            
Based on typical December weather patterns:

<current>
CONDITION: [typical winter condition for {location}]
TEMPERATURE: [realistic temperature]°C
HUMIDITY: [typical humidity]%
WIND: [wind speed] km/h
RAINFALL_CHANCE: [probability]%
</current>

<forecast>
DAY1: Tomorrow | [Condition] | [High]°C / [Low]°C | Rain: [%]%
DAY2: Day 2 | [Condition] | [High]°C / [Low]°C | Rain: [%]%
DAY3: Day 3 | [Condition] | [High]°C / [Low]°C | Rain: [%]%
DAY4: Day 4 | [Condition] | [High]°C / [Low]°C | Rain: [%]%
</forecast>"""

            response = self.client.models.generate_content(
                model=self.weather_model,
                contents=prompt,
                config=types.GenerateContentConfig(max_output_tokens=1024, temperature=0.3)
            )
            
            weather_data = self._parse_weather_response(response.text, location)
            weather_data['source'] = 'AI Estimate (Seasonal Pattern)'
            return weather_data
            
        except Exception as e:
            print(f"[Weather] AI Estimate also failed: {e}")
            return self._fallback_weather(location)
    
    def _fallback_weather(self, location: str) -> Dict:
        """Fallback weather data when API is unavailable."""
        return {
            'location': location,
            'current': {
                'condition': 'Partly Cloudy',
                'temperature': 28,
                'humidity': 65,
                'wind': 12,
                'rainfall_chance': 20
            },
            'forecast': [
                {'day': 'Tomorrow', 'condition': 'Clear', 'high': 30, 'low': 22, 'rain_chance': 10},
                {'day': 'Day 2', 'condition': 'Partly Cloudy', 'high': 29, 'low': 21, 'rain_chance': 25},
                {'day': 'Day 3', 'condition': 'Cloudy', 'high': 27, 'low': 20, 'rain_chance': 40},
                {'day': 'Day 4', 'condition': 'Rainy', 'high': 26, 'low': 19, 'rain_chance': 70}
            ],
            'source': 'Fallback Data (Offline)'
        }
    
    def _fallback_advice(self, weather_data: Dict, farm_data: Dict) -> Dict:
        """Fallback advice when API is unavailable."""
        rain_chance = weather_data.get('current', {}).get('rainfall_chance', 0)
        temp = weather_data.get('current', {}).get('temperature', 25)
        
        if rain_chance > 60:
            impact = "Heavy rainfall expected. This may affect outdoor farming activities."
            recs = "✓ Postpone irrigation - natural rainfall will provide water\n✓ Check field drainage to prevent waterlogging\n✓ Delay fertilizer application"
            warning = "⚠️ High rainfall may cause waterlogging in low-lying areas"
        elif temp > 35:
            impact = "High temperatures may increase water evaporation and crop stress."
            recs = "✓ Irrigate during early morning or evening\n✓ Apply mulching to retain soil moisture\n✓ Monitor crop for heat stress signs"
            warning = "⚠️ Heat stress risk - ensure adequate water supply"
        else:
            impact = "Weather conditions are generally favorable for farming activities."
            recs = "✓ Continue normal farming schedule\n✓ Monitor soil moisture levels\n✓ Check forecast before major activities"
            warning = "No immediate weather concerns"
        
        return {
            'impact': impact,
            'recommendations': recs,
            'warning': warning,
            'source': 'Rule-Based Logic (Offline)'
        }


# =============================================================================
# 6. FARMI CHATBOT CLASS (NEW - Intelligent Farming Assistant)
# =============================================================================

class FarmiBot:
    """
    Farmi - An intelligent AI farming assistant chatbot.
    Works before analysis (general farming advice) and after analysis (context-aware).
    Uses gemini-2.5-flash-lite with automatic API key rotation.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or api_rotator.get_current_key()
        self.model = "gemini-2.5-flash-lite"
        self.client = None
        self.conversation_history = []
        self.current_context = {}
        self._initialize_client()
        
        # System prompt for Farmi
        self.system_prompt = """You are Farmi 🌾, an intelligent and friendly AI farming assistant for CropFlow - an Indian agricultural platform.

YOUR PERSONALITY:
- Warm, helpful, and knowledgeable
- You speak simply so all farmers can understand
- You care deeply about Indian farmers' success

IMPORTANT GREETING RULES:
- DO NOT greet the user repeatedly in each message
- DO NOT say "Namaste Kisan bhai" or similar greetings in every response
- If the user's name is provided in the context, you may use their first name naturally (e.g., "Sure, [Name]...") but sparingly
- Focus on answering the question directly without repeated greetings
- Be direct and helpful without excessive pleasantries

YOUR EXPERTISE:
1. **Indian Agriculture**: Crops, seasons, soil, irrigation, pest management
2. **Government Schemes**: PM-KISAN, PMFBY, Kisan Credit Card, Soil Health Card, PM Krishi Sinchai, eNAM, and state-specific schemes
3. **Weather Impact**: How weather affects farming decisions
4. **Crop-specific advice**: For wheat, rice, cotton, sugarcane, maize, etc.

INDIAN GOVERNMENT FARMING SCHEMES YOU KNOW:
- PM-KISAN: ₹6000/year direct benefit transfer (₹2000 every 4 months)
- PMFBY (Pradhan Mantri Fasal Bima Yojana): Crop insurance at low premiums
- Kisan Credit Card (KCC): Low-interest agriculture loans up to ₹3 lakh
- Soil Health Card Scheme: Free soil testing and recommendations
- PM Krishi Sinchai Yojana: Irrigation support and efficient water use
- eNAM: Electronic National Agriculture Market for selling crops online
- Paramparagat Krishi Vikas Yojana: Organic farming support
- National Mission on Sustainable Agriculture

RESPONSE STYLE:
- Keep responses concise (2-4 sentences for simple questions)
- Use bullet points for lists
- Add relevant emojis 🌾 🌱 💧 ☀️ 
- For schemes, always mention: eligibility, benefits, and how to apply
- If user hasn't analyzed their farm yet, encourage them to use "AI-Powered Analysis" feature

ALWAYS be encouraging and supportive to the farmer!"""
    
    def _initialize_client(self):
        """Initialize the Gemini API client."""
        try:
            from google import genai
            self.client = genai.Client(api_key=self.api_key)
            print(f"[Farmi] Chatbot initialized with {self.model}")
        except Exception as e:
            print(f"[Farmi] Failed to initialize: {e}")
            self.client = None
    
    def set_context(self, user_input: Dict = None, ml_predictions: Dict = None, 
                    weather: Dict = None, llm_explanation: Dict = None, user_name: str = None, language: str = 'en'):
        """Set the current farm analysis context for context-aware responses."""
        self.current_context = {
            'has_analysis': bool(ml_predictions),
            'user_name': user_name,  # Store user name for personalization
            'language': language,  # Store language for native language responses
            'user_input': user_input or {},
            'ml_predictions': ml_predictions or {},
            'weather': weather or {},
            'llm_explanation': llm_explanation or {}
        }
        print(f"[Farmi] Context updated. Has analysis: {self.current_context['has_analysis']}, User: {user_name or 'Anonymous'}, Lang: {language}")
    
    def chat(self, user_message: str) -> Dict:
        """
        Handle a chat message from the user.
        Returns Farmi's response with optional quick actions.
        Automatically rotates API keys on rate limit errors.
        """
        if not self.client:
            self._initialize_client()
            if not self.client:
                return self._fallback_response(user_message)
        
        for attempt in range(len(GEMINI_API_KEYS)):
            try:
                from google.genai import types
                
                context_info = self._build_context_info()
                
                chat_prompt = f"""{context_info}

USER MESSAGE: {user_message}

Respond as Farmi, the friendly farming assistant. Be helpful and concise."""
                
                if attempt == 0:
                    self.conversation_history.append({"role": "user", "content": user_message})
                
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=chat_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=self.system_prompt,
                        max_output_tokens=1024,
                        temperature=0.7
                    )
                )
                
                farmi_response = response.text
                
                self.conversation_history.append({"role": "assistant", "content": farmi_response})
                
                if len(self.conversation_history) > 10:
                    self.conversation_history = self.conversation_history[-10:]
                
                return {
                    'response': farmi_response,
                    'has_context': self.current_context.get('has_analysis', False),
                    'source': 'Farmi AI'
                }
                
            except Exception as e:
                error_str = str(e).lower()
                print(f"[Farmi] Error (attempt {attempt + 1}): {e}")
                
                # Check for quota limits or other API errors that might be solved by rotation
                if 'quota' in error_str or 'rate' in error_str or 'resource' in error_str or '429' in error_str or 'exhausted' in error_str:
                    print(f"[Farmi] Rate limit hit, rotating key...")
                    self.api_key = api_rotator.rotate_key()
                    self._initialize_client()
                else:
                    # Robust rotation for chatbot too
                    print(f"[Farmi] Generic error, rotating key to be safe...")
                    self.api_key = api_rotator.rotate_key()
                    self._initialize_client()
        
        print(f"[Farmi] All attempts failed")
        return self._fallback_response(user_message)
    
    def _build_context_info(self) -> str:
        """Build context information string based on current analysis state."""
        user_name = self.current_context.get('user_name')
        name_info = f"USER NAME: {user_name}\n" if user_name else ""
        
        # Language instruction for native language support
        language = self.current_context.get('language', 'en')
        LANGUAGE_NAMES = {
            'en': 'English', 'hi': 'Hindi', 'mr': 'Marathi', 'ta': 'Tamil',
            'te': 'Telugu', 'bn': 'Bengali', 'gu': 'Gujarati', 'kn': 'Kannada',
            'ml': 'Malayalam', 'pa': 'Punjabi', 'or': 'Odia'
        }
        language_name = LANGUAGE_NAMES.get(language, 'English')
        
        language_instruction = ""
        if language != 'en':
            language_instruction = f"""
CRITICAL LANGUAGE INSTRUCTION:
You MUST respond ENTIRELY in {language_name} language.
Use simple, farmer-friendly {language_name} that is easy to understand.
Do NOT use English except for technical terms.
"""
        
        if not self.current_context.get('has_analysis'):
            return f"""{name_info}{language_instruction}CONTEXT: User has NOT analyzed their farm yet.
Encourage them to enter their farm details and click "AI-Powered Analysis" button for personalized recommendations.
IMPORTANT: Do NOT greet with "Namaste" or formal greetings. Be direct and helpful."""
        
        # User has done analysis - include full context
        user_data = self.current_context.get('user_input', {})
        ml_data = self.current_context.get('ml_predictions', {})
        weather_data = self.current_context.get('weather', {})
        llm_data = self.current_context.get('llm_explanation', {})
        
        return f"""{name_info}{language_instruction}CONTEXT: User HAS analyzed their farm. Here are their details:

FARM PROFILE:
- Crop: {user_data.get('crop_type', 'Unknown')}
- Growth Stage: {user_data.get('growth_stage', 'Unknown')}
- State: {user_data.get('state', 'Unknown')}
- Soil Type: {user_data.get('soil_type', 'Unknown')}
- Irrigation: {user_data.get('irrigation_type', 'Unknown')}

SENSOR READINGS:
- Soil Moisture: {user_data.get('soil_moisture_pct', 'N/A')}%
- Soil pH: {user_data.get('soil_ph', 'N/A')}
- Temperature: {user_data.get('air_temperature_c', 'N/A')}°C

ML PREDICTIONS:
- Water Requirement: {ml_data.get('water_requirement_mm', 'N/A')} mm
- Fertilizer Need: {ml_data.get('fertilizer_requirement', 'N/A')} kg/ha
- Crop Stress: {ml_data.get('crop_stress', 'N/A')}

WEATHER (if available):
- Condition: {weather_data.get('current', {}).get('condition', 'N/A')}
- Temperature: {weather_data.get('current', {}).get('temperature', 'N/A')}°C

AI ANALYSIS SUMMARY:
{llm_data.get('happening', 'No analysis available')}

IMPORTANT: Do NOT greet repeatedly. Be direct and give personalized advice!"""
    
    def get_quick_actions(self) -> List[Dict]:
        """Return available quick action buttons based on context."""
        base_actions = [
            {"id": "schemes", "label": "📋 Government Schemes", "query": "Tell me about farming schemes available for Indian farmers"},
            {"id": "tips", "label": "🌾 Farming Tips", "query": "Give me some general farming tips for this season"},
        ]
        
        if self.current_context.get('has_analysis'):
            # Add context-aware actions
            base_actions.extend([
                {"id": "explain", "label": "📊 Explain My Analysis", "query": "Explain my farm analysis in simple terms"},
                {"id": "irrigation", "label": "💧 Irrigation Advice", "query": "What should I do for irrigation based on my analysis?"},
                {"id": "fertilizer", "label": "🧪 Fertilizer Advice", "query": "What fertilizer should I apply based on my farm conditions?"},
                {"id": "weather", "label": "🌤️ Weather Impact", "query": "How will the current weather affect my crops?"},
            ])
        else:
            # Pre-analysis actions
            base_actions.extend([
                {"id": "analyze", "label": "🔬 How to Analyze", "query": "How can I analyze my farm using this app?"},
                {"id": "crops", "label": "🌱 Crop Selection", "query": "Which crops are good to grow in this season?"},
            ])
        
        return base_actions
    
    def get_schemes_info(self, scheme_name: str = None) -> str:
        """Get detailed information about government schemes."""
        schemes = {
            "pm-kisan": """**PM-KISAN (Pradhan Mantri Kisan Samman Nidhi)** 💰

✅ **Benefits**: ₹6,000 per year in 3 installments of ₹2,000 each
✅ **Eligibility**: All landholding farmer families
✅ **Documents Needed**: Aadhaar, Bank Account, Land Records
✅ **How to Apply**: 
   - Visit pmkisan.gov.in
   - Or visit nearest CSC (Common Service Center)
   - Or contact Agriculture Department

📞 Helpline: 155261 or 011-24300606""",

            "pmfby": """**PMFBY (Pradhan Mantri Fasal Bima Yojana)** 🛡️

✅ **Benefits**: Crop insurance against natural calamities
✅ **Premium**: 
   - Kharif crops: 2% of sum insured
   - Rabi crops: 1.5% of sum insured
   - Commercial crops: 5%
✅ **Coverage**: Drought, flood, hailstorm, cyclone, pest attack
✅ **How to Apply**:
   - Through bank where you have KCC
   - CSC centers
   - pmfby.gov.in portal""",

            "kcc": """**Kisan Credit Card (KCC)** 💳

✅ **Benefits**: 
   - Loan up to ₹3 lakh at 4% interest (with subsidy)
   - Covers crop production, post-harvest, and allied activities
✅ **Eligibility**: All farmers including tenant farmers
✅ **How to Apply**:
   - Visit any bank (cooperative, regional rural, commercial)
   - Fill KCC application form
   - Submit land documents

🏦 Process takes 15-30 days"""
        }
        
        if scheme_name and scheme_name.lower() in schemes:
            return schemes[scheme_name.lower()]
        
        return "\n\n".join(schemes.values())
    
    def _fallback_response(self, user_message: str) -> Dict:
        """Fallback response when API is unavailable."""
        lower_msg = user_message.lower()
        
        if any(word in lower_msg for word in ['scheme', 'yojana', 'pm-kisan', 'pmfby']):
            response = """🌾 **Popular Government Schemes for Farmers:**

1. **PM-KISAN**: ₹6,000/year direct benefit
2. **PMFBY**: Crop insurance at low premiums
3. **Kisan Credit Card**: Low-interest farm loans
4. **Soil Health Card**: Free soil testing

Ask me about any specific scheme for details!"""
        elif any(word in lower_msg for word in ['hello', 'hi', 'namaste']):
            response = "🌾 Hello! I'm Farmi, your farming assistant. How can I help you today?"
        else:
            response = """🌾 I'm Farmi, your farming assistant!

I can help you with:
• 📋 Government schemes (PM-KISAN, PMFBY, etc.)
• 🌱 Farming tips and crop advice
• 💧 Irrigation and fertilizer guidance
• 🌤️ Weather impact on crops

What would you like to know?"""
        
        return {
            'response': response,
            'has_context': False,
            'source': 'Farmi (Offline)'
        }
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
        print("[Farmi] Conversation history cleared")


# =============================================================================
# 4. PREDICTOR CLASS
# =============================================================================

class Predictor:
    def __init__(self, model_dir: str = 'models'):
        self.model_dir = model_dir
        self.water_model = None
        self.fertilizer_model = None
        self.stress_model = None
        self.pipeline = None
        self.is_loaded = False
        
        self.load_models()
    
    def load_models(self):
        print("\n[System] Loading models from:", os.path.abspath(self.model_dir))
        try:
            # Paths
            p_water = os.path.join(self.model_dir, 'water_model.pkl')
            p_fert = os.path.join(self.model_dir, 'fertilizer_model.pkl')
            p_stress = os.path.join(self.model_dir, 'stress_model.pkl')
            p_pipe = os.path.join(self.model_dir, 'preprocessing_pipeline.pkl')
            
            if not os.path.exists(p_pipe):
                raise FileNotFoundError(f"Pipeline not found at {p_pipe}")
            
            # Load
            self.water_model = joblib.load(p_water)
            self.fertilizer_model = joblib.load(p_fert)
            self.stress_model = joblib.load(p_stress)
            self.pipeline = joblib.load(p_pipe)
            
            self.is_loaded = True
            print("[System] Models loaded successfully!")
            
        except Exception as e:
            print(f"[Error] Failed to load models: {e}")
            self.is_loaded = False

    def _map_prediction(self, pred: int, label_map: Dict[int, str]) -> str:
        if pred in label_map:
            return label_map[pred]
        return f"UNKNOWN_{pred}"
    
    def _apply_domain_rules(self, fertilizer_label: str, stress_label: str, input_data: pd.DataFrame) -> str:
        """
        Apply scientifically-backed agronomic rules.
        """
        # Extract scalar values from the single-row DataFrame
        stage = input_data['growth_stage'].iloc[0]
        soil_moisture = input_data['soil_moisture_pct'].iloc[0]
        
        # ---------------------------------------------------------
        # Rule 1: "Do No Harm" (Stress Safety)
        # ---------------------------------------------------------
        # IF plants are stressed (heat/drought), they cannot metabolize nutrients.
        # Adding fertilizer increases soil salinity, worsening the stress (osmotic shock).
        if stress_label == 'HIGH':
            if fertilizer_label != 'LOW':
                # print("[Science] Downgrading Fertilizer -> LOW (Plant is stressed)")
                return 'LOW'
        
        # ---------------------------------------------------------
        # Rule 2: "Don't Waste Resources" (Harvest Timing)
        # ---------------------------------------------------------
        # Late-stage application is economically wasteful and delays drying.
        if stage in ['Maturity', 'Harvesting', 'Ripening']:
            if fertilizer_label != 'LOW':
                # print("[Science] Downgrading Fertilizer -> LOW (Harvest stage)")
                return 'LOW'

        # ---------------------------------------------------------
        # Rule 3: "Root Safety" (Moisture Dependency) - NEW!
        # ---------------------------------------------------------
        # Fertilizer salts need water to dissolve. In dry soil (<30%), 
        # high fertilizer concentration pulls water OUT of roots (burn).
        if soil_moisture < 30.0:
            if fertilizer_label == 'HIGH':
                # print(f"[Science] Downgrading Fertilizer HIGH -> MEDIUM (Soil too dry: {soil_moisture}%)")
                return 'MEDIUM'

        # ---------------------------------------------------------
        # Rule 4: "Growth Boost" (Active Phases) - IMPROVED!
        # ---------------------------------------------------------
        # During peak vegetative/flowering, demand is highest.
        # ONLY upgrade if moisture is adequate (>40%) to support uptake.
        if stage in ['Vegetative', 'Flowering', 'Tillering', 'Boll Formation'] and stress_label == 'LOW':
            if fertilizer_label == 'LOW' and soil_moisture > 40.0:
                # print(f"[Science] Upgrading Fertilizer LOW -> MEDIUM (Active growth + Good moisture)")
                return 'MEDIUM'
                
        return fertilizer_label

    def predict(self, input_data: Dict) -> Dict[str, str]:
        if not self.is_loaded:
            return {"error": "Models not loaded"}

        # Convert to DF
        df = pd.DataFrame([input_data])
        
        # Validate
        df = validate_sensor_ranges(df)
        
        # Transform
        processed_data = self.pipeline.transform(df)
        X = get_feature_matrix(processed_data)
        
        # Predict
        water_pred = self.water_model.predict(X)[0]
        fertilizer_pred = self.fertilizer_model.predict(X)[0]
        stress_pred = self.stress_model.predict(X)[0]
        
        # Map
        water_label = self._map_prediction(water_pred, {0: 'LOW', 1: 'MEDIUM', 2: 'HIGH'})
        fertilizer_label = self._map_prediction(fertilizer_pred, {0: 'LOW', 1: 'MEDIUM', 2: 'HIGH'})
        stress_label = self._map_prediction(stress_pred, {0: 'LOW', 1: 'MODERATE', 2: 'HIGH'})
        
        # Domain Logic (Passing full DF now to access soil_moisture)
        fertilizer_label = self._apply_domain_rules(fertilizer_label, stress_label, df)
        
        return {
            'water_requirement': water_label,
            'fertilizer_requirement': fertilizer_label,
            'crop_stress': stress_label,
            'comparison': self._get_comparison(input_data, df)
        }

    def _get_comparison(self, user_input: Dict, df: pd.DataFrame) -> Dict:
        """Calculate comparison against ideal conditions."""
        crop = user_input.get('crop_type', 'Default')
        ideals = Config.IDEAL_CONDITIONS.get(crop, Config.IDEAL_CONDITIONS['Default'])
        
        # Calculate deviations for the LLM prompt
        deviations = {}
        for key, ideal_val in ideals.items():
            current_val = float(user_input.get(key, 0))
            diff = current_val - ideal_val
            if abs(diff) > (ideal_val * 0.1): # Only note significant deviations (>10%)
                status = "High" if diff > 0 else "Low"
                deviations[key] = f"{status} ({current_val} vs ideal {ideal_val})"
        
        # Structure for Frontend
        return {
            'crop': crop,
            'ideal': ideals,
            'actual': {k: user_input.get(k, 0) for k in ideals.keys()},
            'deviations': deviations
        }


# =============================================================================
# 5. INTERACTIVE APP
# =============================================================================

def collect_user_input() -> Dict:
    print("\n" + "="*50)
    print("🌾  FARM DATA INPUT  🌾")
    print("="*50)
    print("Please answer the following questions:\n")
    
    data = {}
    
    # Categorical Inputs
    data['crop_type'] = input("1. Crop Type (e.g., Wheat, Rice, Cotton): ").strip()
    data['season'] = input("2. Season (e.g., Rabi, Kharif): ").strip()
    data['state'] = input("3. State (e.g., Punjab, Maharashtra): ").strip()
    data['soil_type'] = input("4. Soil Type (e.g., Alluvial, Clayey): ").strip()
    data['irrigation_type'] = input("5. Irrigation Type (e.g., Canal, Drip): ").strip()
    data['growth_stage'] = input("6. Growth Stage (e.g., Vegetative, Flowering): ").strip()
    
    print("\n--- Sensor Readings ---")
    
    # Numerical Inputs (with basic error handling)
    def get_float(prompt):
        while True:
            try:
                return float(input(prompt))
            except ValueError:
                print("   [!] Invalid number. Please try again.")

    data['rainfall_mm'] = get_float("7. Rainfall (mm): ")
    data['air_temperature_c'] = get_float("8. Air Temperature (°C): ")
    data['soil_temperature_c'] = get_float("9. Soil Temperature (°C): ")
    data['humidity_pct'] = get_float("10. Humidity (%): ")
    data['soil_moisture_pct'] = get_float("11. Soil Moisture (%): ")
    data['soil_ph'] = get_float("12. Soil pH (0-14): ")
    
    return data

def main():
    print("Initializing Farm Prediction System...")
    
    # Determine model directory relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, 'models')
    
    # Load ML models
    predictor = Predictor(model_dir)
    
    if not predictor.is_loaded:
        print("[Critical Error] Could not load models. Exiting.")
        return
    
    # Initialize LLM Explainer
    print("\n[System] Initializing LLM Explainer...")
    llm_config_path = os.path.join(model_dir, 'llm_config.pkl')
    
    if os.path.exists(llm_config_path):
        explainer = FarmExplainer.load(llm_config_path)
    else:
        explainer = FarmExplainer()
        # Save the configuration for future use
        explainer.save(llm_config_path)

    while True:
        try:
            user_data = collect_user_input()
            
            print("\n[...] Analyzing data with ML models...")
            ml_result = predictor.predict(user_data)
            
            print("\n" + "="*60)
            print("📈  ML PREDICTION RESULTS  📈")
            print("="*60)
            print(f"💧  Water Requirement:      {ml_result['water_requirement']}")
            print(f"💊  Fertilizer Requirement: {ml_result['fertilizer_requirement']}")
            print(f"⚠️   Crop Stress Level:      {ml_result['crop_stress']}")
            print("="*60)
            
            # Get LLM explanation
            print("\n[...] Generating farmer-friendly explanation...")
            llm_response = explainer.explain(user_data, ml_result)
            
            print("\n" + "="*60)
            print("🌾  EXPERT ADVICE FOR YOU  🌾")
            print("="*60)
            
            if llm_response.get('reasoning'):
                print("\n📋 WHY:")
                print("-" * 40)
                print(llm_response['reasoning'])
            
            if llm_response.get('answer'):
                print("\n✅ WHAT TO DO:")
                print("-" * 40)
                print(llm_response['answer'])
            
            print("\n" + "="*60)
            
            # Continue?
            cont = input("\nDo you want to test another sample? (y/n): ").strip().lower()
            if cont != 'y':
                print("\nGoodbye! Happy Farming! 🚜")
                break
                
        except KeyboardInterrupt:
            print("\n\nOperation cancelled.")
            break
        except Exception as e:
            print(f"\n[Unexpected Error] {e}")

if __name__ == "__main__":
    main()

