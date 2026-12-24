package com.nizar.venueguard.recognition;

import com.nizar.venueguard.enrollment.EnrollmentProfile;
import com.nizar.venueguard.vision.FaceDetection;
import com.nizar.venueguard.vision.FaceExtractor;
import com.nizar.venueguard.vision.ImageLoader;
import com.nizar.venueguard.vision.SFaceEmbedder;
import com.nizar.venueguard.vision.YuNetFaceDetector;
import org.bytedeco.opencv.opencv_core.Mat;

import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

public final class FaceRecognitionService {

    /** The value OpenCV recommends for SFace with cosine similarity. */
    public static final double DEFAULT_COSINE_THRESHOLD = 0.363;
    public static final double DEFAULT_REVIEW_MARGIN = 0.05;

    private final FaceExtractor extractor;
    private final ProfileMatcher matcher;

    public FaceRecognitionService(
            int maximumImageDimension,
            YuNetFaceDetector detector,
            SFaceEmbedder embedder
    ) {
        this(
                new FaceExtractor(maximumImageDimension, detector, embedder),
                new ProfileMatcher(DEFAULT_COSINE_THRESHOLD, DEFAULT_REVIEW_MARGIN)
        );
    }

    public FaceRecognitionService(FaceExtractor extractor, ProfileMatcher matcher) {
        this.extractor = Objects.requireNonNull(extractor, "Extractor cannot be null");
        this.matcher = Objects.requireNonNull(matcher, "Matcher cannot be null");
    }

    public List<FaceDetection> detect(Mat image) {
        return extractor.detect(image);
    }

    /** Recognises the only face in a photograph. */
    public RecognitionResult recognize(Path queryImage, EnrollmentProfile profile) {
        return recognize(queryImage, List.of(profile));
    }

    public RecognitionResult recognize(Path queryImage, List<EnrollmentProfile> profiles) {
        try (Mat image = ImageLoader.loadColour(queryImage)) {
            return recognize(image, extractor.detectSingle(image), profiles);
        }
    }

    /** Recognises one face that was already located in the image. */
    public RecognitionResult recognize(
            Mat image,
            FaceDetection detection,
            List<EnrollmentProfile> profiles
    ) {
        return matcher.match(extractor.embed(image, detection), profiles);
    }
}
