from backend import run_travel_agent

query = "Plan a 7 days trip from Nepal to Thailand under 2 lakhs"

# run_travel_agent sends events: each agent starting and finishing, then the answer
for event in run_travel_agent(query, thread_id="test-1"):
    if event["type"] == "step_start":
        print("...", event["label"])
    elif event["type"] == "answer":
        print("\nFLIGHTS:\n", event["flight_results"])
        print("\nHOTELS:\n", event["hotel_results"])
        print("\nANSWER:\n", event["answer"])
