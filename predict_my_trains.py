# predict_my_trains.py
from complete_trained_model import predict_priority, pretty_print_prediction

# Your 6 trains data - replace with your actual data
my_trains = [
    {
        "id": 7654,
        "type": "express",  # Must be one of: express, local, freight, regional
        "rel_arrival": 10.0,    # Minutes relative to current time (can be negative)
        "rel_departure": 25.0,  # Minutes until departure
        "delay": 5.0,           # Minutes of delay
        "passengers": 180,      # Number of passengers
        "platform": 1           # Platform number
    },
    {
        "id": 876,
        "type": "local",
        "rel_arrival": -5.0,    # Already arrived 5 minutes ago
        "rel_departure": 15.0,
        "delay": 12.0,
        "passengers": 90,
        "platform": 3
    },
    {
        "id": 34556,
        "type": "freight",
        "rel_arrival": 20.0,
        "rel_departure": 60.0,
        "delay": 30.0,
        "passengers": 0,
        "platform": 12
    },
    {
        "id": 5675,
        "type": "regional", 
        "rel_arrival": 8.0,
        "rel_departure": 35.0,
        "delay": 8.0,
        "passengers": 120,
        "platform": 2
    },
    {
        "id": 2343,
        "type": "express",
        "rel_arrival": 15.0,
        "rel_departure": 40.0,
        "delay": 2.0,
        "passengers": 200,
        "platform": 4
    },
    {
        "id": 1234,
        "type": "local",
        "rel_arrival": 0.0,     # Arriving now
        "rel_departure": 20.0,
        "delay": 18.0,
        "passengers": 85,
        "platform": 6
    }
]

print("🚂 PREDICTING PRIORITY FOR YOUR 6 TRAINS...")
priority_order, scores = predict_priority(my_trains)
pretty_print_prediction(my_trains, priority_order, scores)