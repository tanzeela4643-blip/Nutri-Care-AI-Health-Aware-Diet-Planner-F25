"""Real callable Python tools implementing all 8 Nutri-Care AI agent capabilities."""

import json
from datetime import date
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from database.connection import SessionLocal, get_db_session
from services.food_service import (
    analyze_food_text,
    check_food_safety,
    find_matching_food,
    food_item_to_dict,
    get_daily_summary,
    get_weekly_progress,
    list_all_foods,
    log_food_entry,
)
from services.grocery_service import generate_grocery_list_from_plan, get_latest_grocery_list
from services.meal_service import (
    generate_weekly_meal_plan,
    get_active_meal_plan,
    recommend_meal_alternatives,
    replace_meal_in_plan,
    resolve_day_number_for_plan,
)
from services.nutrition_service import (
    ProfileInput,
    add_user_allergy,
    get_user_profile_summary,
    save_user_profile,
)


class EmptyInput(BaseModel):
    """Empty schema for parameterless retrieval tools."""


class UpdateProfileToolInput(BaseModel):
    """Schema for updating the user's nutrition profile and targets."""

    full_name: Optional[str] = Field(default=None, description="User full name")
    age: Optional[int] = Field(default=None, ge=13, le=100, description="Age in years")
    sex: Optional[Literal["male", "female"]] = Field(default=None, description="Biological sex for BMR equation")
    weight_kg: Optional[float] = Field(default=None, ge=30.0, le=250.0, description="Weight in kilograms")
    height_cm: Optional[float] = Field(default=None, ge=110.0, le=230.0, description="Height in centimeters")
    activity_level: Optional[Literal["sedentary", "light", "moderate", "active", "very_active"]] = None
    goal: Optional[Literal["lose_weight", "maintain", "gain_muscle", "balanced_wellness"]] = None
    budget_tier: Optional[Literal["affordable", "moderate", "flexible"]] = None
    diet_type: Optional[Literal["standard_halal", "vegetarian", "eggetarian", "pescatarian"]] = None
    allergies: Optional[list[str]] = Field(default=None, description="Complete list of allergies if updating")
    disliked_foods: Optional[list[str]] = None
    preferred_foods: Optional[list[str]] = None
    health_conditions: Optional[list[str]] = None
    medical_notes: Optional[str] = None


class GenerateMealPlanInput(BaseModel):
    """Schema for generating a personalized 7-day Pakistani meal plan."""

    budget_tier: Optional[Literal["affordable", "moderate", "flexible"]] = Field(
        default=None, description="Optional budget override"
    )
    plan_title: Optional[str] = Field(default=None, description="Optional custom title")
    confirmed: bool = Field(
        default=False,
        description="Set true if user confirmed overwriting an existing active meal plan, or no active plan exists.",
    )


class GetMealPlanInput(BaseModel):
    """Schema for retrieving the saved meal plan or a specific day."""

    day_number: Optional[int] = Field(default=None, ge=1, le=7, description="Optional day 1-7 filter")
    only_today: bool = Field(default=False, description="Set true to retrieve only today's meals")


class AnalyzeFoodInput(BaseModel):
    """Schema for analyzing Pakistani dishes and portion sizes."""

    food_description: str = Field(
        min_length=2,
        description="Dish or meal description with household portions, e.g. '2 chapatis and 1 katori masoor daal'",
    )


class RecommendAlternativesInput(BaseModel):
    """Schema for recommending healthier or more affordable Pakistani meal alternatives."""

    meal_slot: Literal["breakfast", "lunch", "snack", "dinner"] = Field(
        default="dinner", description="Meal slot to replace"
    )
    exclude_ingredients: list[str] = Field(
        default_factory=list, description="Unavailable or unwanted ingredients, e.g. ['chicken']"
    )
    budget_tier: Literal["affordable", "moderate", "flexible"] = Field(
        default="affordable", description="Target budget tier"
    )
    day_number: Optional[int] = Field(default=None, ge=1, le=7, description="Day 1-7, defaults to today")


class ReplaceMealInput(BaseModel):
    """Schema for selectively replacing a single meal in the saved plan."""

    day_number: Optional[int] = Field(default=None, ge=1, le=7, description="Day 1-7, defaults to today")
    meal_slot: Literal["breakfast", "lunch", "snack", "dinner"] = Field(description="Meal slot to replace")
    new_food_name: str = Field(min_length=2, description="Chosen replacement Pakistani meal name")
    confirmed: bool = Field(
        default=False,
        description="Must be true only after the user explicitly confirms replacing the saved meal.",
    )


class LogFoodInput(BaseModel):
    """Schema for logging daily food intake."""

    food_description: str = Field(min_length=2, description="Food description with portions")
    meal_slot: Literal["breakfast", "lunch", "snack", "dinner"] = Field(default="lunch")


class SearchFoodDbInput(BaseModel):
    """Schema for searching the structured Pakistani food database."""

    query: Optional[str] = Field(default=None, description="Dish name, Urdu name, or ingredient keyword")
    category: Optional[str] = Field(default=None, description="Optional food category filter")
    budget_tier: Optional[Literal["affordable", "moderate", "premium"]] = None
    season: Optional[Literal["all", "summer", "winter"]] = None


class CheckSafetyInput(BaseModel):
    """Schema for checking dish/ingredient safety against saved allergies and diet rules."""

    dish_or_ingredients: str = Field(min_length=2, description="Dish name or comma-separated ingredients")


class AddAllergyInput(BaseModel):
    """Schema for saving a new allergy restriction."""

    allergen: str = Field(min_length=2, description="Allergen name, e.g. dairy, peanuts, eggs, gluten")
    notes: str = Field(default="")


class GroceryListInput(BaseModel):
    """Schema for generating or retrieving a categorized grocery list."""

    regenerate: bool = Field(default=True, description="Generate fresh list from active meal plan")


def build_nutricare_tools(user_id: int, session_factory=SessionLocal) -> list:
    """Create bound LangChain tools scoped to a user_id and SQLAlchemy session factory."""

    @tool("get_user_nutrition_profile", args_schema=EmptyInput)
    def get_user_nutrition_profile() -> str:
        """Retrieve saved user profile, BMI, BMR, TDEE, nutrition targets, allergies, and preferences."""
        with get_db_session(session_factory) as session:
            summary = get_user_profile_summary(session, user_id)
            return json.dumps(summary, indent=2)

    @tool("update_user_nutrition_profile", args_schema=UpdateProfileToolInput)
    def update_user_nutrition_profile(
        full_name: Optional[str] = None,
        age: Optional[int] = None,
        sex: Optional[Literal["male", "female"]] = None,
        weight_kg: Optional[float] = None,
        height_cm: Optional[float] = None,
        activity_level: Optional[Literal["sedentary", "light", "moderate", "active", "very_active"]] = None,
        goal: Optional[Literal["lose_weight", "maintain", "gain_muscle", "balanced_wellness"]] = None,
        budget_tier: Optional[Literal["affordable", "moderate", "flexible"]] = None,
        diet_type: Optional[Literal["standard_halal", "vegetarian", "eggetarian", "pescatarian"]] = None,
        allergies: Optional[list[str]] = None,
        disliked_foods: Optional[list[str]] = None,
        preferred_foods: Optional[list[str]] = None,
        health_conditions: Optional[list[str]] = None,
        medical_notes: Optional[str] = None,
    ) -> str:
        """Update user profile measurements/goals/preferences and recalculate BMI, BMR, TDEE, and safe targets."""
        with get_db_session(session_factory) as session:
            current = get_user_profile_summary(session, user_id)
            payload = ProfileInput(
                full_name=full_name if full_name is not None else current["full_name"],
                age=age if age is not None else current["age"],
                sex=sex if sex is not None else current["sex"],
                weight_kg=weight_kg if weight_kg is not None else current["weight_kg"],
                height_cm=height_cm if height_cm is not None else current["height_cm"],
                activity_level=activity_level if activity_level is not None else current["activity_level"],
                goal=goal if goal is not None else current["goal"],
                budget_tier=budget_tier if budget_tier is not None else current["budget_tier"],
                diet_type=diet_type if diet_type is not None else current["diet_type"],
                allergies=allergies if allergies is not None else current["allergies"],
                disliked_foods=disliked_foods if disliked_foods is not None else current["disliked_foods"],
                preferred_foods=preferred_foods if preferred_foods is not None else current["preferred_foods"],
                health_conditions=health_conditions if health_conditions is not None else current["health_conditions"],
                medical_notes=medical_notes if medical_notes is not None else current["medical_notes"],
            )
            saved = save_user_profile(session, user_id, payload)
            return json.dumps(saved, indent=2)

    @tool("generate_7day_meal_plan", args_schema=GenerateMealPlanInput)
    def generate_7day_meal_plan(
        budget_tier: Optional[Literal["affordable", "moderate", "flexible"]] = None,
        plan_title: Optional[str] = None,
        confirmed: bool = False,
    ) -> str:
        """Generate and save a personalized 7-day Pakistani meal plan respecting allergies, preferences, and budget."""
        with get_db_session(session_factory) as session:
            existing = get_active_meal_plan(session, user_id)
            if existing is not None and not confirmed:
                return json.dumps(
                    {
                        "status": "confirmation_required",
                        "message": (
                            f"An active meal plan ('{existing['title']}') already exists. "
                            "Ask the user to confirm before replacing the entire 7-day plan."
                        ),
                        "existing_plan_id": existing["id"],
                    }
                )
            plan = generate_weekly_meal_plan(
                session, user_id, budget_tier=budget_tier, plan_title=plan_title
            )
            return json.dumps(
                {
                    "status": "created",
                    "plan_id": plan["id"],
                    "title": plan["title"],
                    "daily_calorie_target": plan["daily_calorie_target"],
                    "budget_tier": plan["budget_tier"],
                    "days": plan["days"],
                },
                indent=2,
            )

    @tool("get_saved_meal_plan", args_schema=GetMealPlanInput)
    def get_saved_meal_plan(day_number: Optional[int] = None, only_today: bool = False) -> str:
        """Retrieve the user's saved active 7-day meal plan or a single day's meals."""
        with get_db_session(session_factory) as session:
            plan = get_active_meal_plan(session, user_id)
            if plan is None:
                return json.dumps({"status": "not_found", "message": "No active meal plan saved yet."})
            if only_today or day_number is not None:
                resolved_day = resolve_day_number_for_plan(plan, day_number=day_number)
                return json.dumps(
                    {
                        "plan_id": plan["id"],
                        "title": plan["title"],
                        "day_number": resolved_day,
                        "meals": plan["days"].get(resolved_day, []),
                    },
                    indent=2,
                )
            return json.dumps(
                {
                    "plan_id": plan["id"],
                    "title": plan["title"],
                    "start_date": plan["start_date"],
                    "daily_calorie_target": plan["daily_calorie_target"],
                    "days": plan["days"],
                },
                indent=2,
            )

    @tool("analyze_pakistani_food", args_schema=AnalyzeFoodInput)
    def analyze_pakistani_food(food_description: str) -> str:
        """Analyze Pakistani dishes and household portions (roti, katori, cup, tbsp) for macros, safety, and tips."""
        with get_db_session(session_factory) as session:
            result = analyze_food_text(session, food_description, user_id=user_id)
            return json.dumps(result, indent=2)

    @tool("recommend_healthy_alternatives", args_schema=RecommendAlternativesInput)
    def recommend_healthy_alternatives(
        meal_slot: Literal["breakfast", "lunch", "snack", "dinner"] = "dinner",
        exclude_ingredients: Optional[list[str]] = None,
        budget_tier: Literal["affordable", "moderate", "flexible"] = "affordable",
        day_number: Optional[int] = None,
    ) -> str:
        """Recommend healthier/affordable Pakistani alternatives and compare nutrition against the saved meal."""
        with get_db_session(session_factory) as session:
            recs = recommend_meal_alternatives(
                session,
                user_id=user_id,
                meal_slot=meal_slot,
                exclude_ingredients=exclude_ingredients or [],
                budget_tier=budget_tier,
                day_number=day_number,
            )
            return json.dumps(recs, indent=2)

    @tool("replace_saved_meal", args_schema=ReplaceMealInput)
    def replace_saved_meal(
        meal_slot: Literal["breakfast", "lunch", "snack", "dinner"],
        new_food_name: str,
        day_number: Optional[int] = None,
        confirmed: bool = False,
    ) -> str:
        """Replace a single meal in the saved 7-day plan. Requires confirmed=True after user approval."""
        if not confirmed:
            return json.dumps(
                {
                    "status": "confirmation_required",
                    "message": (
                        f"Please ask the user to confirm replacing {meal_slot} with '{new_food_name}' "
                        "before modifying the saved meal plan."
                    ),
                }
            )
        with get_db_session(session_factory) as session:
            updated = replace_meal_in_plan(
                session,
                user_id=user_id,
                day_number=day_number,
                meal_slot=meal_slot,
                new_food_name=new_food_name,
            )
            return json.dumps({"status": "updated", **updated}, indent=2)

    @tool("log_daily_food_intake", args_schema=LogFoodInput)
    def log_daily_food_intake(
        food_description: str,
        meal_slot: Literal["breakfast", "lunch", "snack", "dinner"] = "lunch",
    ) -> str:
        """Analyze a food description and log it to today's FoodLog, returning updated daily totals."""
        with get_db_session(session_factory) as session:
            analysis = analyze_food_text(session, food_description, user_id=user_id)
            totals = analysis["totals"]
            if totals["calories"] <= 0:
                return json.dumps(
                    {
                        "status": "unmatched",
                        "message": "Could not match that dish in the food database to estimate calories reliably. Please specify a known Pakistani dish or log manually in Food Tracker.",
                        "analysis": analysis,
                    },
                    indent=2,
                )
            entry = log_food_entry(
                session,
                user_id=user_id,
                food_name=food_description,
                calories=totals["calories"],
                protein_g=totals["protein_g"],
                carbs_g=totals["carbs_g"],
                fat_g=totals["fat_g"],
                fiber_g=totals["fiber_g"],
                meal_slot=meal_slot,
                portion_label=", ".join(i["portion_label"] for i in analysis["items"]),
                source="agent",
                is_estimated=analysis["has_unverified_estimates"],
            )
            daily = get_daily_summary(session, user_id, date.today())
            return json.dumps(
                {
                    "status": "logged",
                    "logged_entry": entry,
                    "daily_summary": daily,
                    "safety_alerts": analysis["safety_alerts"],
                },
                indent=2,
            )

    @tool("get_nutrition_progress_summary", args_schema=EmptyInput)
    def get_nutrition_progress_summary() -> str:
        """Get today's calorie/macro intake vs targets and 7-day weekly nutrition summary."""
        with get_db_session(session_factory) as session:
            daily = get_daily_summary(session, user_id, date.today())
            weekly = get_weekly_progress(session, user_id, days=7)
            return json.dumps({"today": daily, "weekly": weekly}, indent=2)

    @tool("search_pakistani_food_database", args_schema=SearchFoodDbInput)
    def search_pakistani_food_database(
        query: Optional[str] = None,
        category: Optional[str] = None,
        budget_tier: Optional[Literal["affordable", "moderate", "premium"]] = None,
        season: Optional[Literal["all", "summer", "winter"]] = None,
    ) -> str:
        """Search the structured Pakistani food database for dishes, household units, cost, and verified status."""
        with get_db_session(session_factory) as session:
            foods = list_all_foods(session, category=category)
            if query:
                q = query.strip().lower()
                matched = find_matching_food(session, q)
                filtered = [
                    f
                    for f in foods
                    if q in f["name"].lower()
                    or q in f["urdu_name"].lower()
                    or any(q in ing.lower() for ing in f["ingredients"])
                ]
                if matched:
                    mdict = food_item_to_dict(matched)
                    if all(x["id"] != mdict["id"] for x in filtered):
                        filtered.insert(0, mdict)
                foods = filtered
            if budget_tier:
                foods = [f for f in foods if f["budget_tier"] == budget_tier]
            if season and season != "all":
                foods = [f for f in foods if f["season"] in (season, "all")]
            return json.dumps(foods[:10], indent=2)

    @tool("check_allergy_and_diet_safety", args_schema=CheckSafetyInput)
    def check_allergy_and_diet_safety(dish_or_ingredients: str) -> str:
        """Validate a dish or ingredient list against the user's saved allergies and dietary restrictions."""
        with get_db_session(session_factory) as session:
            profile = get_user_profile_summary(session, user_id)
            matched = find_matching_food(session, dish_or_ingredients)
            if matched is not None:
                fdict = food_item_to_dict(matched)
                res = check_food_safety(fdict, profile["allergies"], profile["diet_type"])
                return json.dumps({"dish": fdict["name"], "ingredients": fdict["ingredients"], **res}, indent=2)
            # Treat comma-separated input as explicit ingredients if comma present, else unknown ingredients!
            if "," in dish_or_ingredients:
                ingredients = [x.strip() for x in dish_or_ingredients.split(",") if x.strip()]
                res = check_food_safety(None, profile["allergies"], profile["diet_type"], custom_ingredients=ingredients)
                return json.dumps({"dish": "Custom ingredients", "ingredients": ingredients, **res}, indent=2)
            res = check_food_safety(None, profile["allergies"], profile["diet_type"])
            return json.dumps({"dish": dish_or_ingredients, **res}, indent=2)

    @tool("add_user_allergy_restriction", args_schema=AddAllergyInput)
    def add_user_allergy_restriction(allergen: str, notes: str = "") -> str:
        """Save a new strict food allergy or intolerance to the user's profile."""
        with get_db_session(session_factory) as session:
            updated = add_user_allergy(session, user_id, allergen, notes=notes)
            return json.dumps({"status": "saved", "allergies": updated}, indent=2)

    @tool("generate_weekly_grocery_list", args_schema=GroceryListInput)
    def generate_weekly_grocery_list(regenerate: bool = True) -> str:
        """Generate a categorized Pakistani grocery list from the saved meal plan with affordable substitutes."""
        with get_db_session(session_factory) as session:
            if regenerate:
                glist = generate_grocery_list_from_plan(session, user_id)
            else:
                glist = get_latest_grocery_list(session, user_id)
                if glist is None:
                    glist = generate_grocery_list_from_plan(session, user_id)
            return json.dumps(glist, indent=2)

    return [
        get_user_nutrition_profile,
        update_user_nutrition_profile,
        generate_7day_meal_plan,
        get_saved_meal_plan,
        analyze_pakistani_food,
        recommend_healthy_alternatives,
        replace_saved_meal,
        log_daily_food_intake,
        get_nutrition_progress_summary,
        search_pakistani_food_database,
        check_allergy_and_diet_safety,
        add_user_allergy_restriction,
        generate_weekly_grocery_list,
    ]
