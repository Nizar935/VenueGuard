package com.nizar.venueguard.database;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Statement;
import java.util.List;
import java.util.Objects;

public final class VenueGuardDatabase {

    private static final Path DEFAULT_DATABASE_PATH =
            Path.of(
                    "data",
                    "database",
                    "venueguard.db"
            );

    private static final int CURRENT_VERSION = 1;

    private static final List<String> VERSION_1 = List.of(
            "ALTER TABLE identities ADD COLUMN consent_at_utc TEXT",
            "ALTER TABLE identities ADD COLUMN consent_recorded_by TEXT",

            """
            ALTER TABLE recognition_events ADD COLUMN outcome TEXT NOT NULL
                DEFAULT 'UNKNOWN'
                CHECK (outcome IN ('RECOGNISED', 'REVIEW', 'UNKNOWN'))
            """,
            """
            UPDATE recognition_events SET outcome = 'RECOGNISED'
            WHERE recognized = 1
            """,
            "ALTER TABLE recognition_events ADD COLUMN candidate_name TEXT",
            """
            ALTER TABLE recognition_events ADD COLUMN review_status TEXT NOT NULL
                DEFAULT 'NOT_REQUIRED'
                CHECK (review_status IN
                    ('NOT_REQUIRED', 'PENDING', 'CONFIRMED', 'REJECTED'))
            """,
            "ALTER TABLE recognition_events ADD COLUMN reviewed_by TEXT",
            "ALTER TABLE recognition_events ADD COLUMN reviewed_at_utc TEXT",
            """
            CREATE INDEX idx_recognition_events_review
            ON recognition_events (review_status)
            """,

            """
            CREATE TABLE users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL
                    CHECK (role IN ('VIEWER', 'OPERATOR', 'ADMIN')),
                enabled INTEGER NOT NULL DEFAULT 1
                    CHECK (enabled IN (0, 1)),
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until_utc TEXT,
                created_at_utc TEXT NOT NULL
            )
            """,

            """
            CREATE TABLE audit_logs (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                occurred_at_utc TEXT NOT NULL,
                username TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT NOT NULL
            )
            """,
            """
            CREATE TRIGGER audit_logs_no_update
            BEFORE UPDATE ON audit_logs
            BEGIN SELECT RAISE(ABORT, 'Audit entries cannot be changed'); END
            """,
            """
            CREATE TRIGGER audit_logs_no_delete
            BEFORE DELETE ON audit_logs
            BEGIN SELECT RAISE(ABORT, 'Audit entries cannot be deleted'); END
            """,

            """
            CREATE TABLE venues (
                venue_id INTEGER PRIMARY KEY AUTOINCREMENT,
                venue_name TEXT NOT NULL COLLATE NOCASE UNIQUE
            )
            """,
            """
            CREATE TABLE cameras (
                camera_id INTEGER PRIMARY KEY AUTOINCREMENT,
                venue_id INTEGER NOT NULL REFERENCES venues (venue_id),
                camera_name TEXT NOT NULL,
                device_index INTEGER NOT NULL UNIQUE
                    CHECK (device_index >= 0)
            )
            """,
            "INSERT INTO venues (venue_name) VALUES ('Main venue')",
            """
            INSERT INTO cameras (venue_id, camera_name, device_index)
            SELECT venue_id, 'Built-in webcam', 0 FROM venues
            """
    );

    private final Path databasePath;

    public VenueGuardDatabase() {
        this(DEFAULT_DATABASE_PATH);
    }

    public VenueGuardDatabase(Path databasePath) {
        Objects.requireNonNull(
                databasePath,
                "Database path cannot be null"
        );

        this.databasePath =
                databasePath
                        .toAbsolutePath()
                        .normalize();
    }

    public Connection openConnection()
            throws IOException, SQLException {
        Path parentDirectory =
                databasePath.getParent();

        if (parentDirectory != null) {
            Files.createDirectories(
                    parentDirectory
            );
        }

        String connectionUrl =
                "jdbc:sqlite:" + databasePath;

        Connection connection =
                DriverManager.getConnection(
                        connectionUrl
                );

        try {
            configureConnection(connection);
            return connection;
        } catch (SQLException exception) {
            connection.close();
            throw exception;
        }
    }

    /**
     * Creates the database, or upgrades one from an earlier version.
     * Existing data is kept, and a backup is written before any upgrade.
     */
    public void initialize()
            throws IOException, SQLException {
        createOriginalTables();

        try (Connection connection = openConnection()) {
            if (schemaVersion(connection) < CURRENT_VERSION) {
                backUp(connection);
                upgrade(connection);
            }
        }
    }

    private static int schemaVersion(
            Connection connection
    ) throws SQLException {
        try (
                Statement statement = connection.createStatement();
                ResultSet results =
                        statement.executeQuery("PRAGMA user_version")
        ) {
            return results.next() ? results.getInt(1) : 0;
        }
    }

    private void backUp(Connection connection)
            throws IOException, SQLException {
        try (
                Statement statement = connection.createStatement();
                ResultSet results = statement.executeQuery(
                        """
                        SELECT (SELECT COUNT(*) FROM identities)
                             + (SELECT COUNT(*) FROM recognition_events)
                        """
                )
        ) {
            if (results.next() && results.getLong(1) == 0) {
                return;
            }
        }

        Path backup =
                databasePath.resolveSibling(
                        databasePath.getFileName()
                                + ".before-v" + CURRENT_VERSION
                );

        if (Files.exists(backup)) {
            return;
        }

        try (
                PreparedStatement statement =
                        connection.prepareStatement("VACUUM INTO ?")
        ) {
            statement.setString(1, backup.toString());
            statement.execute();
        }
    }

    /** Everything happens in one transaction, so it cannot stop half way. */
    private static void upgrade(Connection connection)
            throws SQLException {
        connection.setAutoCommit(false);

        try (Statement statement = connection.createStatement()) {
            for (String sql : VERSION_1) {
                statement.executeUpdate(sql);
            }

            statement.executeUpdate(
                    "PRAGMA user_version = " + CURRENT_VERSION
            );
            connection.commit();
        } catch (SQLException exception) {
            connection.rollback();
            throw exception;
        }
    }

    private void createOriginalTables()
            throws IOException, SQLException {
        try (
                Connection connection =
                        openConnection();

                Statement statement =
                        connection.createStatement()
        ) {
            statement.executeUpdate(
                    """
                    CREATE TABLE IF NOT EXISTS identities (
                        identity_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        person_name TEXT NOT NULL
                            COLLATE NOCASE
                            UNIQUE,
                        profile_path TEXT NOT NULL UNIQUE,
                        enabled INTEGER NOT NULL DEFAULT 1
                            CHECK (enabled IN (0, 1)),
                        registered_at_utc TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL
                    )
                    """
            );

            statement.executeUpdate(
                    """
                    CREATE INDEX IF NOT EXISTS
                        idx_identities_enabled
                    ON identities (
                        enabled
                    )
                    """
            );

            statement.executeUpdate(
                    """
                    CREATE TABLE IF NOT EXISTS recognition_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        occurred_at_utc TEXT NOT NULL,
                        identity_label TEXT NOT NULL,
                        recognized INTEGER NOT NULL
                            CHECK (recognized IN (0, 1)),
                        similarity REAL,
                        threshold REAL NOT NULL,
                        camera_index INTEGER NOT NULL,
                        decision_reason TEXT NOT NULL
                    )
                    """
            );

            statement.executeUpdate(
                    """
                    CREATE INDEX IF NOT EXISTS
                        idx_recognition_events_time
                    ON recognition_events (
                        occurred_at_utc
                    )
                    """
            );

            statement.executeUpdate(
                    """
                    CREATE INDEX IF NOT EXISTS
                        idx_recognition_events_identity
                    ON recognition_events (
                        identity_label
                    )
                    """
            );

            statement.executeUpdate(
                    """
                    CREATE INDEX IF NOT EXISTS
                        idx_recognition_events_recognized
                    ON recognition_events (
                        recognized
                    )
                    """
            );
        }
    }

    public Path databasePath() {
        return databasePath;
    }

    private static void configureConnection(
            Connection connection
    ) throws SQLException {
        try (
                Statement statement =
                        connection.createStatement()
        ) {
            statement.execute(
                    "PRAGMA foreign_keys = ON"
            );

            statement.execute(
                    "PRAGMA busy_timeout = 5000"
            );

            statement.execute(
                    "PRAGMA journal_mode = WAL"
            );
        }
    }
}