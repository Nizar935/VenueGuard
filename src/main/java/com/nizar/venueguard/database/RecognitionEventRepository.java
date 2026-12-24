package com.nizar.venueguard.database;

import com.nizar.venueguard.recognition.RecognitionOutcome;

import java.io.IOException;
import java.sql.Connection;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

public final class RecognitionEventRepository {

    private final VenueGuardDatabase database;

    public RecognitionEventRepository(VenueGuardDatabase database) {
        this.database = Objects.requireNonNull(database, "Database cannot be null");
    }

    public void save(RecognitionEvent event) throws IOException, SQLException {
        Objects.requireNonNull(event, "Recognition event cannot be null");

        try (
                Connection connection = database.openConnection();
                PreparedStatement statement = connection.prepareStatement(
                        """
                        INSERT INTO recognition_events (
                            occurred_at_utc, identity_label, recognized, similarity,
                            threshold, camera_index, decision_reason,
                            outcome, candidate_name, review_status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """)
        ) {
            boolean needsReview = event.outcome() == RecognitionOutcome.REVIEW;

            statement.setString(1, event.occurredAtUtc().toString());
            statement.setString(2, event.identityLabel());
            statement.setInt(3, event.outcome() == RecognitionOutcome.RECOGNISED ? 1 : 0);
            statement.setDouble(4, event.similarity());
            statement.setDouble(5, event.threshold());
            statement.setInt(6, event.cameraIndex());
            statement.setString(7, event.decisionReason());
            statement.setString(8, event.outcome().name());
            statement.setString(9, event.candidateName());
            statement.setString(10, (needsReview
                    ? ReviewStatus.PENDING : ReviewStatus.NOT_REQUIRED).name());
            statement.executeUpdate();
        }
    }

    public List<StoredRecognitionEvent> findRecent(int maximumResults)
            throws IOException, SQLException {
        return search(EventFilter.recent(maximumResults));
    }

    public List<StoredRecognitionEvent> search(EventFilter filter)
            throws IOException, SQLException {
        StringBuilder sql = new StringBuilder("SELECT * FROM recognition_events WHERE 1 = 1");
        List<Object> values = new ArrayList<>();

        if (filter.nameContains() != null && !filter.nameContains().isBlank()) {
            sql.append(" AND (instr(lower(identity_label), lower(?)) > 0"
                    + " OR instr(lower(coalesce(candidate_name, '')), lower(?)) > 0)");
            values.add(filter.nameContains().trim());
            values.add(filter.nameContains().trim());
        }

        if (filter.outcome() != null) {
            sql.append(" AND outcome = ?");
            values.add(filter.outcome().name());
        }

        if (filter.reviewStatus() != null) {
            sql.append(" AND review_status = ?");
            values.add(filter.reviewStatus().name());
        }

        if (filter.from() != null) {
            sql.append(" AND occurred_at_utc >= ?");
            values.add(filter.from().toString());
        }

        if (filter.before() != null) {
            sql.append(" AND occurred_at_utc < ?");
            values.add(filter.before().toString());
        }

        sql.append(" ORDER BY occurred_at_utc DESC, event_id DESC LIMIT ?");
        values.add(filter.maximumResults());

        try (
                Connection connection = database.openConnection();
                PreparedStatement statement = connection.prepareStatement(sql.toString())
        ) {
            for (int index = 0; index < values.size(); index++) {
                statement.setObject(index + 1, values.get(index));
            }

            try (ResultSet results = statement.executeQuery()) {
                List<StoredRecognitionEvent> events = new ArrayList<>();

                while (results.next()) {
                    events.add(readEvent(results));
                }

                return List.copyOf(events);
            }
        }
    }

    /** Records a person's decision. An event can only be reviewed once. */
    public void review(long eventId, boolean confirmed, String reviewer)
            throws IOException, SQLException {
        try (
                Connection connection = database.openConnection();
                PreparedStatement statement = connection.prepareStatement(
                        """
                        UPDATE recognition_events
                        SET review_status = ?, reviewed_by = ?, reviewed_at_utc = ?
                        WHERE event_id = ? AND review_status = 'PENDING'
                        """)
        ) {
            statement.setString(1, (confirmed
                    ? ReviewStatus.CONFIRMED : ReviewStatus.REJECTED).name());
            statement.setString(2, reviewer);
            statement.setString(3, Instant.now().toString());
            statement.setLong(4, eventId);

            if (statement.executeUpdate() != 1) {
                throw new IllegalArgumentException("This event is not waiting for review");
            }
        }
    }

    public int deleteBefore(Instant cutoff) throws IOException, SQLException {
        return delete("DELETE FROM recognition_events WHERE occurred_at_utc < ?",
                cutoff.toString());
    }

    /** Removes every event that names a person, for the right to be forgotten. */
    public int deleteForPerson(String personName) throws IOException, SQLException {
        return delete(
                """
                DELETE FROM recognition_events
                WHERE identity_label = ?1 COLLATE NOCASE OR candidate_name = ?1 COLLATE NOCASE
                """,
                personName);
    }

    private int delete(String sql, String value) throws IOException, SQLException {
        try (
                Connection connection = database.openConnection();
                PreparedStatement statement = connection.prepareStatement(sql)
        ) {
            statement.setString(1, value);
            return statement.executeUpdate();
        }
    }

    public long count() throws IOException, SQLException {
        try (
                Connection connection = database.openConnection();
                PreparedStatement statement =
                        connection.prepareStatement("SELECT COUNT(*) FROM recognition_events");
                ResultSet results = statement.executeQuery()
        ) {
            return results.next() ? results.getLong(1) : 0;
        }
    }

    private static StoredRecognitionEvent readEvent(ResultSet results) throws SQLException {
        double similarity = results.getDouble("similarity");
        Double storedSimilarity = results.wasNull() ? null : similarity;

        return new StoredRecognitionEvent(
                results.getLong("event_id"),
                Instant.parse(results.getString("occurred_at_utc")),
                results.getString("identity_label"),
                RecognitionOutcome.valueOf(results.getString("outcome")),
                results.getString("candidate_name"),
                storedSimilarity,
                results.getDouble("threshold"),
                results.getInt("camera_index"),
                results.getString("decision_reason"),
                ReviewStatus.valueOf(results.getString("review_status")),
                results.getString("reviewed_by")
        );
    }
}
