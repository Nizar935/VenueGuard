package com.nizar.venueguard.database;

import com.nizar.venueguard.recognition.RecognitionOutcome;
import com.nizar.venueguard.recognition.RecognitionResult;

import java.time.Instant;
import java.util.Objects;

/** A recognition decision that is about to be stored. */
public record RecognitionEvent(
        Instant occurredAtUtc,
        String identityLabel,
        RecognitionOutcome outcome,
        String candidateName,
        double similarity,
        double threshold,
        int cameraIndex,
        String decisionReason
) {

    public RecognitionEvent {
        Objects.requireNonNull(occurredAtUtc, "Event time cannot be null");
        Objects.requireNonNull(outcome, "Outcome cannot be null");
        identityLabel = requireText(identityLabel, "Identity label");
        candidateName = requireText(candidateName, "Candidate name");
        decisionReason = requireText(decisionReason, "Decision reason");

        if (!Double.isFinite(similarity)) {
            throw new IllegalArgumentException("Similarity must be finite");
        }

        if (!Double.isFinite(threshold) || threshold < -1 || threshold > 1) {
            throw new IllegalArgumentException("Threshold must be between -1 and 1");
        }

        if (cameraIndex < 0) {
            throw new IllegalArgumentException("Camera index cannot be negative");
        }
    }

    public static RecognitionEvent from(
            RecognitionResult result, Instant time, int cameraIndex) {
        String reason = switch (result.outcome()) {
            case RECOGNISED -> "SIMILARITY_AT_OR_ABOVE_THRESHOLD";
            case REVIEW -> "TOO_CLOSE_TO_CALL";
            case UNKNOWN -> "SIMILARITY_BELOW_THRESHOLD";
        };

        return new RecognitionEvent(
                time, result.identity(), result.outcome(), result.candidate(),
                result.similarity(), result.threshold(), cameraIndex, reason);
    }

    private static String requireText(String value, String description) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(description + " cannot be blank");
        }

        return value.trim();
    }
}
