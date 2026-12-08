# Nutri-Care AI — Autonomous Pakistani Nutrition Agent

Nutri-Care AI is a full-stack Python nutrition platform built with **Streamlit**, **LangGraph**, **Google Gemini**, **SQLite + SQLAlchemy**, **Pydantic**, **Pandas**, and **Plotly**. It goes beyond static calorie calculators by orchestrating real Python tools to manage personalized nutrition targets, Pakistani 7-day meal plans, dish & portion analysis, allergy safety, daily tracking, and categorized grocery lists.

## Key Capabilities

- **Nutrition Profile Agent**: Collects age, weight, height, sex, activity level, goals, allergies, and preferences; computes BMI (screening), Mifflin-St Jeor BMR, TDEE, and safe calorie/macro targets.
- **Personalized Diet Planning Agent**: Generates 7-day Pakistani meal plans (breakfast, lunch, snack, dinner) using local dishes, household measurements, budget tiers, and allergy/dietary rules.
- **Intelligent Food Analysis Agent**: Parses natural Pakistani meal descriptions (`roti`, `chapati`, `katori`, `cup`, `tbsp`, `plate`), estimates macros/fiber, flags uncertainty, and highlights strengths & practical improvements.
- **Smart Meal Recommendation Agent**: Finds affordable/healthy Pakistani swaps when ingredients are unavailable and selectively replaces individual meals without overwriting the rest of the plan.
- **Nutrition Tracking & Analytics**: Logs daily meals, compares intake against targets, records weight/hydration check-ins, and renders interactive Plotly weekly charts.
- **Pakistani Food Intelligence**: Local SQLite food reference distinguishing verified USDA/FCT-Pakistan entries from estimated home recipes.
- **Allergy & Medical Safety**: Strict allergen exclusion, refuses to assume unknown-ingredient dishes are safe, enforces safe calorie floors, and advises consulting healthcare professionals for medical conditions.
- **AI Grocery Assistant**: Aggregates duplicate ingredients across the 7-day plan, organizes items by category, and suggests affordable Pakistani swaps.

## Project Structure

```text
nutri-care-ai/
├── app.py                     # Main Streamlit multipage entry point
├── .streamlit/config.toml     # Sage green, cream, and white theme
├── agent/
│   ├── orchestrator.py        # LangGraph StateGraph + Gemini tool-calling loop
│   ├── prompts.py             # Safety-aware system prompt
│   ├── state.py               # Agent state definition
│   └── tools.py               # 13 real callable tools covering all 8 capabilities
├── database/
│   ├── connection.py          # SQLite + SQLAlchemy engine & transactions
│   ├── models.py              # Normalized ORM tables
│   └── seed.py                # Pakistani food seeding & default user bootstrap
├── services/
│   ├── nutrition_service.py   # BMI/BMR/TDEE, targets, profile & allergy persistence
│   ├── food_service.py        # Pakistani portion parser, food analysis, daily tracking
│   ├── meal_service.py        # 7-day planner & selective single-meal swap
│   └── grocery_service.py     # Ingredient aggregation & affordable substitutes
├── ui/
│   ├── dashboard.py           # Home dashboard
│   ├── profile.py             # My Profile
│   ├── planner.py             # AI Diet Planner
│   ├── analyzer.py            # Food Analyzer & Pakistani Food DB browser
│   ├── tracker.py             # Food Tracker
│   ├── progress.py            # My Progress (Plotly analytics)
│   ├── grocery.py             # Grocery Assistant
│   ├── chat.py                # Ask Nutri-Care AI
│   ├── settings.py            # Settings & Medical Safety
│   └── helpers.py             # Plotly charts & shared UI helpers
├── data/
│   └── pakistani_foods.json   # Seed Pakistani food dataset
├── assets/images/             # Editorial Pakistani food photography
├── tests/                     # Pytest suite
├── requirements.txt
├── .env.example
└── .gitignore
```

## Windows Setup

1. **Open PowerShell in the project directory**:
   ```powershell
   cd "C:\Users\ALL AtoZ\.gemini\antigravity\scratch\nutri-care-ai"
   ```

2. **(Optional) Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure your Gemini API key**:
   Copy `.env.example` to `.env` and add your key:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env`:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   GEMINI_MODEL=gemini-2.5-flash
   ```
   *(You can also paste the key directly in the **Settings** page inside the app for the active session.)*

5. **Run the automated tests**:
   ```powershell
   pytest -v
   ```

6. **Launch Nutri-Care AI**:
   ```powershell
   streamlit run app.py
   ```
   Then open `http://localhost:8501` in your browser.

## Medical Disclaimer

Nutri-Care AI is a wellness and nutrition support tool, not a medical diagnosis or treatment system. BMI is a screening metric rather than a diagnosis, BMR/TDEE equations are statistical estimates, and home-cooked Pakistani recipe values carry estimation uncertainty depending on oil/ghee and portion size. Always consult a qualified physician or registered dietitian for medical conditions.
