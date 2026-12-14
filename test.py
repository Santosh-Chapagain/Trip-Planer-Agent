from backend import run_travel_agent

query = "Plan a 4 day trip to Pokhara under 30000 rupees"

# run_travel_agent sends events: each agent starting and finishing, then the answer.
# city is the user's home city. lat and lon would be their live location.
for event in run_travel_agent(query, thread_id="test-1", city="Bharatpur"):
    if event["type"] == "step_start":
        print("...", event["label"])
    elif event["type"] == "answer":
        print("\nTRANSPORT:\n", event["transport_results"])
        print("\nHOTELS:\n", event["hotel_results"])
        print("\nANSWER:\n", event["answer"])
