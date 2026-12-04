# AI Travel Planner – Multi-Agent System

An AI-powered travel planning application built using **Python and Google Gemini LLM**. It uses a multi-agent architecture to recommend travel destinations, estimate trip expenses, and generate day-wise itineraries based on the user's preferences and budget.

The application also converts the generated travel plan into a downloadable PDF document.

## Project Overview

Planning a trip involves several tasks, such as selecting a destination, calculating expenses, and preparing an itinerary. This project simplifies the process using multiple specialized AI agents coordinated by a Gemini LLM orchestrator.

The user provides travel requirements in natural language, and the system generates a personalized travel plan.

## Key Features

- **Destination Recommendation:** Suggests suitable destinations based on starting location, interests, and trip duration.
- **Budget Estimation:** Estimates transportation, accommodation, food, sightseeing, and miscellaneous expenses.
- **Itinerary Generation:** Creates a day-wise travel schedule with morning, afternoon, and evening activities.
- **Multi-Agent Coordination:** Uses Gemini LLM as an orchestrator to select and execute the appropriate agent tools.
- **PDF Generation:** Converts the final travel plan into a PDF document automatically.

## System Architecture

The project follows a multi-agent architecture in which the Gemini LLM acts as the central orchestrator.

```text
             User Input
                  |
                  v
          Gemini LLM Orchestrator
                  |
       +----------+----------+
       |          |          |
       v          v          v
  Destination   Budget   Itinerary
    Agent       Agent      Agent
       |          |          |
       +----------+----------+
                  |
                  v
          Final Travel Plan
                  |
                  v
             PDF Generator
                  |
                  v
          Travel_Plan.pdf
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Gemini API | LLM-based reasoning and orchestration |
| Google GenAI SDK | Gemini API integration and function calling |
| python-dotenv | Secure environment variable management |
| ReportLab | PDF generation |

## Project Structure

```text
AI-Travel-Planner/
│
├── main.py
├── requirements.txt
├── .env
├── .gitignore
│
└── output/
    └── Travel_Plan.pdf
```

**Note:** The `.env` file contains the Gemini API key and should not be uploaded to GitHub.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Travel-Planner.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Travel-Planner
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.env` file in the project directory and add:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace `your_gemini_api_key` with your own Gemini API key.

### 5. Run the Application

```bash
python main.py
```

## Sample User Input

```text
Plan a 3-day trip for 2 people with a total budget
of Rs.15000 starting from Coimbatore.

My interests are nature, waterfalls and adventure.

Suggest destinations, estimate expenses and
prepare an itinerary.
```

## Expected Output

The application generates:

1. Suitable travel destination recommendations.
2. Estimated expenses with category-wise breakdown.
3. Budget feasibility analysis.
4. Day-wise travel itinerary.
5. A PDF file containing the generated travel plan.

The generated PDF is saved in:

```text
output/Travel_Plan.pdf
```

## Multi-Agent Workflow

**1. Destination Agent**

Analyzes the starting location, interests, and trip duration to suggest suitable destinations.

**2. Budget Agent**

Estimates the overall trip expenses and checks whether the estimated cost fits within the user's budget.

**3. Itinerary Agent**

Creates a structured day-wise travel plan based on the selected destination and user interests.

**4. Gemini LLM Orchestrator**

Receives the user's request, determines which agent tools are required, coordinates their execution through function calling, and produces the final response.

**5. PDF Generator**

Converts the final generated travel plan into a formatted PDF document.

## Future Enhancements

- Integration with real-time weather information.
- Live hotel and transportation price integration.
- Google Maps integration for route planning.
- User authentication and travel history.
- Web-based user interface.

## Important Note

Budget calculations and travel recommendations are AI-generated estimates. They are not live price quotations or confirmed bookings. Users should verify transportation costs, accommodation prices, entry fees, permits, and attraction accessibility before travelling.

## License

This project is intended for educational and demonstration purposes.
