
def calculate_drowsiness_score(
    sleepy_eyes,
    ear,
    mar,
    looking_away
):

    score = 0

    if sleepy_eyes >= 1:
        score += 40

    if ear < 0.22:
        score += 30

    if mar > 0.65:
        score += 30

    if looking_away:
        score += 20

    return min(score, 100)