import numpy as np


def calculate_eer(genuine, imposter):
    """
    Calculate the Equal Error Rate (EER) from genuine and imposter similarity scores.

    Parameters:
    genuine (list or array): Similarity scores of same-person pairs.
    imposter (list or array): Similarity scores of different-person pairs.

    Returns:
    tuple: (eer, threshold) - EER in [0, 1] and the threshold where FAR ≈ FRR.
    """
    genuine = np.asarray(genuine)
    imposter = np.asarray(imposter)

    # Candidate thresholds: every unique score, sorted (= sorted(set(genuine + imposter)))
    thresholds = np.unique(np.concatenate([genuine, imposter]))

    # FAR and FRR for all thresholds at once: rows = scores, columns = thresholds
    far = (imposter[:, None] < thresholds).mean(axis=0)
    frr = (genuine[:, None] >= thresholds).mean(axis=0)

    # Threshold where FAR and FRR are closest; EER is their value there, not their difference
    i = np.argmin(np.abs(far - frr))
    eer = (far[i] + frr[i]) / 2
    return eer, thresholds[i]
genuine  = [0.1, 0.05, 0.1]    # distanțe mici
imposter = [0.9, 0.95, 0.9]    # distanțe mari