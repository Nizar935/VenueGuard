package com.nizar.venueguard.database;

import com.nizar.venueguard.recognition.RecognitionOutcome;

import java.time.Instant;

/**
 * @param candidateName the closest enrolled person; null for events stored
 *                      before candidates were recorded
 * @param similarity    null when no score was stored
 * @param reviewedBy    null until somebody reviews the event
 */
public record StoredRecognitionEvent(
        long eventId,
        Instant occurredAtUtc,
        String identityLabel,
        RecognitionOutcome outcome,
        String candidateName,
        Double similarity,
        double threshold,
        int cameraIndex,
        String decisionReason,
        ReviewStatus reviewStatus,
        String reviewedBy
) {

    public boolean recognized() {
        return outcome == RecognitionOutcome.RECOGNISED;
    }
}
