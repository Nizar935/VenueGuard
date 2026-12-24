package com.nizar.venueguard.recognition;

import java.nio.file.Path;
import java.util.Objects;

/**
 * @param identity  the asserted name, or "UNKNOWN" unless the outcome is RECOGNISED
 * @param candidate the closest enrolled person, whatever the outcome
 */
public record RecognitionResult(
        String identity,
        RecognitionOutcome outcome,
        String candidate,
        double similarity,
        double threshold,
        Path bestReference,
        int templatesCompared
) {

    public static final String UNKNOWN = "UNKNOWN";

    public RecognitionResult {
        Objects.requireNonNull(identity, "Identity cannot be null");
        Objects.requireNonNull(outcome, "Outcome cannot be null");
        Objects.requireNonNull(candidate, "Candidate cannot be null");
        Objects.requireNonNull(bestReference, "Best reference cannot be null");

        identity = identity.trim();
        candidate = candidate.trim();
        bestReference = bestReference.toAbsolutePath().normalize();

        if (identity.isBlank() || candidate.isBlank()) {
            throw new IllegalArgumentException("Identity and candidate cannot be blank");
        }

        if (!Double.isFinite(similarity)) {
            throw new IllegalArgumentException("Similarity must be finite");
        }

        if (!Double.isFinite(threshold)) {
            throw new IllegalArgumentException("Threshold must be finite");
        }

        if (templatesCompared <= 0) {
            throw new IllegalArgumentException("At least one template must be compared");
        }
    }

    public boolean recognized() {
        return outcome == RecognitionOutcome.RECOGNISED;
    }
}
