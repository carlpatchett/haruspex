import json

INPUT_JSON = 'predictions.json'
OUTPUT_JSON = 'best_bets.json'
TOP_N = 10  # Number of best bets to output


def find_best_bets(predictions_path, output_path, top_n=10):
    """
    Parse predictions.json, find the N horses with the largest margin to the next best in their race.
    Output to best_bets.json as a list of dicts with race, horse, prediction, and margin info.
    """
    with open(predictions_path, 'r') as f:
        preds = json.load(f)

    best_bets = []

    for track, races in preds.items():
        for racetime, raceinfo in races.items():
            # Skip summary key
            horses = [(h, info) for h, info in raceinfo.items() if h != 'Summary']
            if not horses:
                continue
            # Gather (horse, avg) tuples
            avgs = []
            for horse, info in horses:
                try:
                    avg = float(info['Avg'])
                except (KeyError, ValueError, TypeError):
                    continue
                avgs.append((horse, avg, info))
            if len(avgs) < 2:
                continue  # Need at least 2 horses for a margin
            # Find horse with max avg
            avgs_sorted = sorted(avgs, key=lambda x: x[1], reverse=True)
            top_horse, top_avg, top_info = avgs_sorted[0]
            second_avg = avgs_sorted[1][1]
            margin = top_avg - second_avg
            best_bets.append({
                'Track': track,
                'RaceTime': racetime,
                'Horse': top_horse,
                'Prediction': top_avg,
                'MarginToNext': margin,
                'Predictions': top_info.get('Predictions', {})
            })
    # Sort all best bets by margin descending, then by prediction
    best_bets_sorted = sorted(best_bets, key=lambda x: (x['MarginToNext'], x['Prediction']), reverse=True)[:top_n]
    with open(output_path, 'w') as f:
        json.dump(best_bets_sorted, f, indent=4)
    print(f"Wrote {len(best_bets_sorted)} best bets to {output_path}")

if __name__ == '__main__':
    find_best_bets(INPUT_JSON, OUTPUT_JSON, TOP_N)
