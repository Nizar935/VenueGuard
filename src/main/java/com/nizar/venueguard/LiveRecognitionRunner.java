package com.nizar.venueguard;

import com.nizar.venueguard.camera.LiveFrameRenderer;
import com.nizar.venueguard.camera.LiveRecognitionEngine;
import com.nizar.venueguard.camera.OpenCvFaceAnalyzer;
import com.nizar.venueguard.camera.TrackedFace;
import com.nizar.venueguard.camera.WebcamSource;
import com.nizar.venueguard.config.AppConfig;
import com.nizar.venueguard.database.IdentityRepository;
import com.nizar.venueguard.database.RecognitionEvent;
import com.nizar.venueguard.database.RecognitionEventRepository;
import com.nizar.venueguard.database.VenueGuardDatabase;
import com.nizar.venueguard.enrollment.EnrollmentProfile;
import com.nizar.venueguard.enrollment.EnrollmentProfileStore;
import com.nizar.venueguard.recognition.EnabledProfileLoader;
import org.bytedeco.opencv.opencv_core.Mat;

import java.io.IOException;
import java.nio.file.Path;
import java.sql.SQLException;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import static org.bytedeco.opencv.global.opencv_highgui.destroyAllWindows;
import static org.bytedeco.opencv.global.opencv_highgui.imshow;
import static org.bytedeco.opencv.global.opencv_highgui.waitKey;

/** Developer tool: live recognition in a plain OpenCV window. */
public final class LiveRecognitionRunner {

    private static final int CAMERA_INDEX = 0;
    private static final String WINDOW_NAME = "VenueGuard Live Recognition";

    private LiveRecognitionRunner() {
    }

    public static void main(String[] args) throws IOException, SQLException {
        Path root = Path.of("");
        AppConfig config = AppConfig.load(root);

        VenueGuardDatabase database = new VenueGuardDatabase();
        database.initialize();

        List<EnrollmentProfile> profiles = new EnabledProfileLoader(
                new IdentityRepository(database), new EnrollmentProfileStore()
        ).loadEnabledProfiles();

        if (profiles.isEmpty()) {
            throw new IllegalStateException(
                    "Nobody is enabled with recorded consent. Use the People tab first.");
        }

        RecognitionEventRepository events = new RecognitionEventRepository(database);
        AtomicReference<Mat> latestFrame = new AtomicReference<>();
        AtomicReference<LiveRecognitionEngine.Status> status =
                new AtomicReference<>(LiveRecognitionEngine.Status.STARTING);

        LiveRecognitionEngine.Listener listener = new LiveRecognitionEngine.Listener() {
            @Override
            public void onFrame(Mat frame, List<TrackedFace> faces) {
                closeFrame(latestFrame.getAndSet(LiveFrameRenderer.render(frame, faces)));
            }

            @Override
            public void onEvent(RecognitionEvent event) {
                try {
                    events.save(event);
                    System.out.printf("Stored event: %s, similarity %.4f%n",
                            event.identityLabel(), event.similarity());
                } catch (IOException | SQLException exception) {
                    System.err.println("Could not store event: " + exception.getMessage());
                }
            }

            @Override
            public void onStatus(LiveRecognitionEngine.Status newStatus, String message) {
                status.set(newStatus);
                System.out.println(message);
            }
        };

        System.out.println("Press Q or Escape in the camera window to stop.");

        try (LiveRecognitionEngine engine = new LiveRecognitionEngine(
                () -> new WebcamSource(
                        CAMERA_INDEX, config.cameraWidth(), config.cameraHeight()),
                () -> new OpenCvFaceAnalyzer(root, config),
                profiles, config, CAMERA_INDEX, 2_000, listener
        )) {
            engine.start();

            while (status.get() != LiveRecognitionEngine.Status.FAILED
                    && status.get() != LiveRecognitionEngine.Status.STOPPED) {
                Mat frame = latestFrame.getAndSet(null);

                if (frame != null) {
                    imshow(WINDOW_NAME, frame);
                    frame.close();
                }

                int key = waitKey(10) & 0xFF;

                if (key == 'q' || key == 'Q' || key == 27) {
                    break;
                }
            }
        } finally {
            closeFrame(latestFrame.getAndSet(null));
            destroyAllWindows();
        }
    }

    private static void closeFrame(Mat frame) {
        if (frame != null) {
            frame.close();
        }
    }
}
