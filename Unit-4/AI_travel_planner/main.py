import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from xml.sax.saxutils import escape

# Load environment variables
load_dotenv()

# Gemini API configuration
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)

# Gemini model
MODEL_NAME = "gemini-3.5-flash-lite"

response = client.models.generate_content(
    model=MODEL_NAME,
    contents="Say Hello! I am building an AI Travel Planner."
)

print(response.text)

# Destination Agent
def destination_agent(start_location: str, interests: str, duration: int):
    """
    Suggests suitable travel destinations based on
    starting location, interests and trip duration.

    Args:
        start_location: Starting city of the traveler.
        interests: Travel interests such as nature or adventure.
        duration: Number of travel days.
    """

    prompt = f"""
    You are a Travel Destination Expert.

    Suggest 3 suitable travel destinations based on:

    Starting Location: {start_location}
    Interests: {interests}
    Duration: {duration} days

    For each destination, provide:
    1. Destination name
    2. Why it is suitable
    3. Popular attractions

    Keep the suggestions simple and practical.
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text

# Budget Agent
def budget_agent(destination: str, budget: float, people: int, duration: int):
    """
    Estimates travel expenses and checks whether
    the trip fits within the user's budget.

    Args:
        destination: Selected travel destination.
        budget: Total available budget in rupees.
        people: Number of travelers.
        duration: Number of travel days.
    """

    prompt = f"""
    You are a Travel Budget Expert.

    Estimate the travel expenses for:

    Destination: {destination}
    Total Budget: Rs.{budget}
    Number of People: {people}
    Duration: {duration} days

    Divide the estimated expenses into:
    1. Transportation
    2. Accommodation
    3. Food
    4. Sightseeing
    5. Miscellaneous expenses

    Calculate the total estimated cost.
    Check whether the trip fits within the given budget.

    Provide realistic approximate estimates.
    Clearly mention that prices are estimates and not live quotes.
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text

# Itinerary Agent
def itinerary_agent(destination: str, duration: int, interests: str):
    """
    Creates a day-wise travel itinerary based on
    destination, duration and traveler interests.

    Args:
        destination: Selected travel destination.
        duration: Number of travel days.
        interests: Activities preferred by the traveler.
    """
    prompt = f"""
    You are a Professional Travel Itinerary Planner.

    Create a travel itinerary for:

    Destination: {destination}
    Duration: {duration} days
    Interests: {interests}

    For each day, provide:
    1. Morning activities
    2. Afternoon activities
    3. Evening activities
    4. Important places to visit

    Organize the schedule day by day.
    Keep the itinerary practical and easy to follow.
    Do not invent opening hours or booking availability.
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text
# PDF Generator
def generate_travel_pdf(travel_plan):

    os.makedirs("output", exist_ok=True)

    file_path = "output/Travel_Plan.pdf"

    pdf = SimpleDocTemplate(
        file_path,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Title"],
        textColor=colors.darkblue,
        alignment=1
    )

    content = []

    content.append(
        Paragraph("YOUR TRAVEL PLAN", title_style)
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph("Start --------------------------------", styles["Heading2"])
    )

    for line in travel_plan.split("\n"):

        line = line.strip()

        if line:
            safe_line = escape(line)
            safe_line = safe_line.replace("**", "")

            content.append(
                Paragraph(safe_line, styles["BodyText"])
            )

            content.append(Spacer(1, 6))

    content.append(Spacer(1, 15))

    content.append(
        Paragraph("End --------------------------------", styles["Heading2"])
    )

    pdf.build(content)

    return file_path

# LLM Orchestrator
def run_travel_planner():

    user_request = input("\nEnter your travel requirements: ")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=user_request,
        config=types.GenerateContentConfig(
            tools=[
                destination_agent,
                budget_agent,
                itinerary_agent
            ]
        )
    )
    print("\n========== YOUR TRAVEL PLAN ==========\n")

    print("Start --------------------------------\n")

    print(response.text)

    print("\nEnd ----------------------------------")

    pdf_path = generate_travel_pdf(response.text)

    print("\nYour Travel Plan PDF has been generated!")
    print("File:", pdf_path)

# Main execution
if __name__ == "__main__":
    run_travel_planner()