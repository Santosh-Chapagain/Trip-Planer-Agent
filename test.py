from backend import run_travel_agent

query = "Plan a 7 days trip from Nepal to Thailand under 2 lakhs"

result = run_travel_agent(query, thread_id="test-1")

print("FLIGHTS:\n", result["flight_results"])
print("\nHOTELS:\n", result["hotel_results"])
print("\nFINAL ANSWER:\n", result["answer"])
