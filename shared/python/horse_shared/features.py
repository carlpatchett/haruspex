"""
Feature Column Definitions

Defines the standard feature set used for ML model training and prediction
in the Haruspex horse racing platform.
"""

# Standard feature columns for ML models
feature_cols = [
    'HasSectionalData',
    'Track',
    'Distance',
    'Going',
    'Name',
    'OfficialRating',
    'Jockey',
    'Trainer',
    'Age',
    'Claim',
    'Gear',
    'GearRaw',
    'ClassGrade',
    'RaceType',
    'AgeRange',
    'PrizeMoney',
    'Notes_RanOn',
    'Notes_Led',
    'Notes_StayedOn',
    'Notes_Weakened',
    'Notes_Prominent',
    'Notes_HeldUp',
    'Notes_SlowlyAway',
    'Notes_Improved',
    'Notes_KeptOn',
    'Notes_OnePace',
    'Notes_Headway',
    'Notes_StayedOnWell',
    'Notes_TravelledWell',
    'Notes_NeverNearer',
    'Notes_AlwaysProminent',
    'Notes_TrackedLeaders',
    'SectionalAverageSpeed',
    'SectionalMaxSpeed',
    'SectionalMinSpeed',
    'SectionalSpeedStd',
    'LatePace',
    'EarlyPace',
    'LateVsEarlyPace',
    'OverallAverageSpeed',
    'SectionalAccelerations_mean',
    'SectionalAccelerations_std',
    'SectionalAccelerations_min',
    'SectionalAccelerations_max',
    'SectionalSpeeds_mean',
    'SectionalSpeeds_std',
    'SectionalSpeeds_min',
    'SectionalSpeeds_max',
    'WeightLbs',
]

# Categorical features (subset of feature_cols)
categorical_features = [
    'Track',
    'Distance',
    'Going',
    'Name',
    'Jockey',
    'Trainer',
    'Gear',
    'GearRaw',
    'ClassGrade',
    'RaceType',
    'AgeRange',
    'PrizeMoney',
    'LayoffBucket',
]

# Numeric features (subset of feature_cols)
numeric_features = [
    'HasSectionalData',
    'OfficialRating',
    'Age',
    'Claim',
    'Notes_RanOn',
    'Notes_Led',
    'Notes_StayedOn',
    'Notes_Weakened',
    'Notes_Prominent',
    'Notes_HeldUp',
    'Notes_SlowlyAway',
    'Notes_Improved',
    'Notes_KeptOn',
    'Notes_OnePace',
    'Notes_Headway',
    'Notes_StayedOnWell',
    'Notes_TravelledWell',
    'Notes_NeverNearer',
    'Notes_AlwaysProminent',
    'Notes_TrackedLeaders',
    'SectionalAverageSpeed',
    'SectionalMaxSpeed',
    'SectionalMinSpeed',
    'SectionalSpeedStd',
    'LatePace',
    'EarlyPace',
    'LateVsEarlyPace',
    'OverallAverageSpeed',
    'SectionalAccelerations_mean',
    'SectionalAccelerations_std',
    'SectionalAccelerations_min',
    'SectionalAccelerations_max',
    'SectionalSpeeds_mean',
    'SectionalSpeeds_std',
    'SectionalSpeeds_min',
    'SectionalSpeeds_max',
    'WeightLbs',
]

# Features to exclude from training (leakage or identifiers)
exclude_from_training = [
    'Result',          # Target leakage
    'Winner',          # Target
    'SP',              # Future information
    'SP_Decimal',      # Future information
    'Notes',           # Text (use parsed Notes_* features instead)
    'SectionalTimesByLabel',  # Nested object (use derived features)
    'Name',            # Horse identifier (may cause overfitting)
    'Jockey',          # High cardinality (unless using entity embeddings)
    'Trainer',         # High cardinality (unless using entity embeddings)
]

# Hydrated-only features (not present in scraped data)
hydrated_features = [
    # Temporal features
    'DaysSinceLastRun',
    'FirstRunAfter60Layoff',
    'LayoffBucket',
    
    # Trainer/Jockey form
    'TrainerForm14',
    'JockeyForm14',
    'JockeyTrainerRuns_7d',
    'JockeyTrainerWins_7d',
    'JockeyTrainerStrikeRate_7d',
    'JockeyTrainerRuns_14d',
    'JockeyTrainerWins_14d',
    'JockeyTrainerStrikeRate_14d',
    'JockeyTrainerRuns_30d',
    'JockeyTrainerWins_30d',
    'JockeyTrainerStrikeRate_30d',
    'JockeyTrainerRuns_180d',
    'JockeyTrainerWins_180d',
    'JockeyTrainerStrikeRate_180d',
    
    # Head-to-head
    'HeadToHeadBeaten',
    'HeadToHeadLost',
    
    # Class & Rating
    'ClassChange',
    'ORChange',
    'ORvsRaceAvg',
    'ORRankInField',
    'PercentageWithLowerOR',
    'ORTrend5',
    'ORVolatility',
    'DaysSincePeakOR',
    'ClassMoveFrequency',
    
    # Course/Distance/Going
    'AvgBeatenDist3',
    'AvgBeatenDist5',
    'CourseWinner',
    'DistanceWinner',
    'GoingWinner',
    'TrackWinRate',
    'DistanceWinRate',
    'GoingWinRate',
    'AvgPositionAtTrack',
    'AvgPositionAtDistance',
    'AvgPositionOnGoing',
    'AvgPositionInClass',
    'AvgWinMargin',
    'AvgDefeatMargin',
    
    # Draw features
    'DrawVsWinners',
    'DrawPercentile',
    'DrawPosition',
    'DrawInTopQuartile',
    'DrawInBottomQuartile',
    
    # Changes from last run
    'JockeyChange',
    'TrainerChange',
    
    # Parsed/numeric fields
    'SP_Decimal',
    'DistanceBeatenNum',
    'WeightNum',
    'ClassGradeNum',
    'PrizeMoneyNum',
    
    # Sectional features
    'SectionalSpeeds',
    'SectionalLengths',
    'SectionalAverageSpeed',
    'SectionalMaxSpeed',
    'SectionalMinSpeed',
    'SectionalSpeedStd',
    'LatePace',
    'EarlyPace',
    'LateVsEarlyPace',
    'OverallAverageSpeed',
    'SectionalAccelerations',
    
    # Market features
    'SP_Rank',
    'IsFavorite',
    'IsSecondFavorite',
    'SP_Percentile',
    'SPvsRaceAvg',
    
    # Field composition
    'FieldSize',
    'FieldQualityAvgOR',
    'FieldQualityStdOR',
    
    # Form quality & patterns
    'FormStdDev',
    'FormWeightedAvg',
    'WinStrikeRate5',
    'WinStrikeRate10',
    'WinStrikeRate20',
    'PlaceStrikeRate5',
    'PlaceStrikeRate10',
    'BestPosition5',
    'WorstPosition5',
    'PercentageTop3Finishes',
    'AvgFinishPosition5',
    'AvgFinishPosition10',
    'FormTrend',
    
    # Gear/Equipment
    'GearChange',
    'FirstTimeBlinkers',
    'FirstTimeTongueTie',
    'GearRemoved',
    'DaysSinceGearChange',
    
    # Weight & Age context
    'WeightVsRaceAvg',
    'WeightPercentile',
    'AgeVsOptimalForDistance',
    'WeightPerAge',
    
    # Running style
    'RunStyle_FrontRunner',
    'RunStyle_HoldUp',
    'RunStyle_Closer',
    'TroubledTrip',
    'WideTrip',
    'ClearRun',
    
    # Pace context
    'FrontRunnerCount',
    'CloserCount',
    'PaceAdvantage',
]

