# features_catboost.py
# This file explicitly defines which features are categorical for CatBoost prediction.
catboost_categorical_features = [
    'Track', 'Distance', 'Going', 'Name', 'Jockey', 'Trainer', 'Gear', 'GearRaw',
    'ClassGrade', 'RaceType', 'AgeRange', 'PrizeMoney',
    'Notes_RanOn', 'Notes_Led', 'Notes_StayedOn', 'Notes_Weakened', 'Notes_Prominent',
    'Notes_HeldUp', 'Notes_SlowlyAway', 'Notes_Improved', 'Notes_KeptOn', 'Notes_OnePace',
    'Notes_Headway', 'Notes_StayedOnWell', 'Notes_TravelledWell', 'Notes_NeverNearer',
    'Notes_AlwaysProminent', 'Notes_TrackedLeaders', 'LayoffBucket'
]
