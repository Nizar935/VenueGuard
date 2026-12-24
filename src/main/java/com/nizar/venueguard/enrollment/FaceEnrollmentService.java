package com.nizar.venueguard.enrollment;

import com.nizar.venueguard.vision.FaceExtractor;
import com.nizar.venueguard.vision.ImageLoader;
import com.nizar.venueguard.vision.SFaceEmbedder;
import com.nizar.venueguard.vision.YuNetFaceDetector;
import org.bytedeco.opencv.opencv_core.Mat;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.stream.Stream;

public final class FaceEnrollmentService {

    private final FaceExtractor extractor;

    public FaceEnrollmentService(
            int maximumImageDimension,
            YuNetFaceDetector detector,
            SFaceEmbedder embedder
    ) {
        this(new FaceExtractor(maximumImageDimension, detector, embedder));
    }

    public FaceEnrollmentService(FaceExtractor extractor) {
        this.extractor = Objects.requireNonNull(extractor, "Extractor cannot be null");
    }

    /** Enrols a folder of photographs; the folder name is the person's name. */
    public EnrollmentReport enroll(Path personDirectory) throws IOException {
        Objects.requireNonNull(personDirectory, "Person directory cannot be null");

        Path directory = personDirectory.toAbsolutePath().normalize();

        if (!Files.isDirectory(directory)) {
            throw new IllegalArgumentException(
                    "Enrollment directory does not exist: " + directory);
        }

        if (directory.getFileName() == null) {
            throw new IllegalArgumentException(
                    "Could not determine the person's name from the directory");
        }

        return enroll(directory.getFileName().toString(), findImageFiles(directory));
    }

    /** Enrols the given photographs without copying or keeping them. */
    public EnrollmentReport enroll(String personName, List<Path> imagePaths) {
        if (imagePaths.isEmpty()) {
            throw new IllegalArgumentException("No supported photographs were found");
        }

        List<FaceTemplate> accepted = new ArrayList<>();
        List<RejectedEnrollmentImage> rejected = new ArrayList<>();

        for (Path imagePath : imagePaths) {
            try (Mat image = ImageLoader.loadColour(imagePath)) {
                accepted.add(new FaceTemplate(
                        imagePath,
                        extractor.embed(image, extractor.detectSingle(image))
                ));
            } catch (RuntimeException exception) {
                String reason = exception.getMessage();

                rejected.add(new RejectedEnrollmentImage(
                        imagePath,
                        reason == null || reason.isBlank()
                                ? exception.getClass().getSimpleName()
                                : reason
                ));
            }
        }

        if (accepted.isEmpty()) {
            throw new IllegalStateException(
                    "None of the " + imagePaths.size() + " photographs could be used. First problem: "
                            + rejected.get(0).reason());
        }

        return new EnrollmentReport(new EnrollmentProfile(personName, accepted), rejected);
    }

    public static List<Path> findImageFiles(Path directory) throws IOException {
        try (Stream<Path> files = Files.list(directory)) {
            return files
                    .filter(Files::isRegularFile)
                    .filter(FaceEnrollmentService::isSupportedImage)
                    .sorted(Comparator.comparing(
                            (Path path) -> path.getFileName().toString().toLowerCase(Locale.ROOT)))
                    .toList();
        }
    }

    private static boolean isSupportedImage(Path path) {
        String name = path.getFileName().toString().toLowerCase(Locale.ROOT);

        return name.endsWith(".jpg")
                || name.endsWith(".jpeg")
                || name.endsWith(".png")
                || name.endsWith(".bmp");
    }
}
