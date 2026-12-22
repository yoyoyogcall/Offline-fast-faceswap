package local.faceswap;

import android.app.Activity;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.media.Image;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMetadataRetriever;
import android.media.MediaMuxer;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.provider.OpenableColumns;
import android.view.Gravity;
import android.view.View;
import android.widget.*;

import com.google.android.gms.tasks.Tasks;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import com.google.mlkit.vision.face.FaceLandmark;

import java.io.*;
import java.nio.ByteBuffer;
import java.nio.FloatBuffer;
import java.util.*;

import ai.onnxruntime.*;

public class Main extends Activity {

    private static final int REQ_PHOTO_SRC = 101;
    private static final int REQ_PHOTO_DST = 102;
    private static final int REQ_PHOTO_SAVE = 103;
    private static final int REQ_VIDEO_SRC = 201;
    private static final int REQ_VIDEO_DST = 202;
    private static final int REQ_VIDEO_SAVE = 203;
    private static final int REQ_MODEL_ARC = 301;
    private static final int REQ_MODEL_SWAP = 302;

    private Button tabPhotoBtn, tabVideoBtn;
    private LinearLayout photoPanel, videoPanel, modelCard;
    private TextView modelStatusText, queueStatusText, queuePercentText;
    private ProgressBar progressBar;
    private Button cancelBtn;

    private ImageView pSrcPreview, pDstPreview, pResultPreview;
    private TextView pSrcLabel, pDstLabel;
    private Button pRunBtn, pSaveBtn;

    private ImageView vSrcPreview;
    private TextView vSrcLabel, vDstLabel;
    private Spinner vResSpinner;
    private Button vRunBtn, vSaveBtn;

    private Uri pSrcUri, pDstUri, vSrcUri, vDstUri;
    private Bitmap swappedPhotoResult;
    private File swappedVideoResult;
    private volatile boolean isRunning = false;
    private volatile boolean cancelRequested = false;

    private OrtEnvironment ortEnv;
    private OrtSession arcSession, swapSession;
    private FaceDetector mlDetector;

    private static final float[][] ARCFACE_REF_112 = {
            {38.2946f, 51.6963f},
            {73.5318f, 51.5014f},
            {56.0252f, 71.7366f},
            {41.5493f, 92.3655f},
            {70.7299f, 92.2041f}
    };

    private static final float[][] INSWAPPER_REF_128 = {
            {43.7652f, 59.0815f},
            {84.0363f, 58.8587f},
            {64.0288f, 81.9847f},
            {47.4849f, 105.5606f},
            {80.8342f, 105.3761f}
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        FaceDetectorOptions opts = new FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .build();
        mlDetector = FaceDetection.getClient(opts);

        buildUI();
        checkModels();
    }

    private void buildUI() {
        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(Color.parseColor("#F3F4F6"));
        scroll.setFillViewport(true);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(36, 48, 36, 48);
        scroll.addView(root);

        TextView title = new TextView(this);
        title.setText("Offline AI FaceSwap");
        title.setTextSize(22f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setTextColor(Color.parseColor("#111827"));
        root.addView(title);

        TextView sub = new TextView(this);
        sub.setText("100% On-Device Neural Face Synthesis • Use consenting subjects only");
        sub.setTextSize(12f);
        sub.setTextColor(Color.parseColor("#6B7280"));
        sub.setPadding(0, 4, 0, 24);
        root.addView(sub);

        modelCard = makeCard();
        modelStatusText = new TextView(this);
        modelStatusText.setTextSize(13f);
        modelStatusText.setTextColor(Color.parseColor("#1F2937"));
        modelCard.addView(modelStatusText);

        LinearLayout modelBtns = new LinearLayout(this);
        modelBtns.setOrientation(LinearLayout.HORIZONTAL);
        modelBtns.setPadding(0, 16, 0, 0);

        Button pickArcBtn = makeSmallButton("Load w600k_r500k.onnx", "#374151");
        pickArcBtn.setOnClickListener(v -> pickFile("*/*", REQ_MODEL_ARC));
        LinearLayout.LayoutParams lp1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        lp1.setMargins(0, 0, 10, 0);
        modelBtns.addView(pickArcBtn, lp1);

        Button pickSwapBtn = makeSmallButton("Load inswapper_128.onnx", "#374151");
        pickSwapBtn.setOnClickListener(v -> pickFile("*/*", REQ_MODEL_SWAP));
        LinearLayout.LayoutParams lp2 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        lp2.setMargins(10, 0, 0, 0);
        modelBtns.addView(pickSwapBtn, lp2);

        modelCard.addView(modelBtns);
        root.addView(modelCard);

        LinearLayout tabBar = new LinearLayout(this);
        tabBar.setOrientation(LinearLayout.HORIZONTAL);
        tabBar.setPadding(0, 20, 0, 20);

        tabPhotoBtn = new Button(this);
        tabPhotoBtn.setText("PHOTO SWAP");
        tabPhotoBtn.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams t1 = new LinearLayout.LayoutParams(0, 120, 1f);
        t1.setMargins(0, 0, 10, 0);
        tabBar.addView(tabPhotoBtn, t1);

        tabVideoBtn = new Button(this);
        tabVideoBtn.setText("VIDEO SWAP");
        tabVideoBtn.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams t2 = new LinearLayout.LayoutParams(0, 120, 1f);
        t2.setMargins(10, 0, 0, 0);
        tabBar.addView(tabVideoBtn, t2);

        root.addView(tabBar);

        LinearLayout queueCard = makeCard();
        LinearLayout qTop = new LinearLayout(this);
        qTop.setOrientation(LinearLayout.HORIZONTAL);

        queueStatusText = new TextView(this);
        queueStatusText.setText("Idle • Ready to process");
        queueStatusText.setTextSize(14f);
        queueStatusText.setTypeface(Typeface.DEFAULT_BOLD);
        queueStatusText.setTextColor(Color.parseColor("#111827"));
        qTop.addView(queueStatusText, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        queuePercentText = new TextView(this);
        queuePercentText.setText("0%");
        queuePercentText.setTextSize(14f);
        queuePercentText.setTypeface(Typeface.DEFAULT_BOLD);
        queuePercentText.setTextColor(Color.parseColor("#2563EB"));
        qTop.addView(queuePercentText);
        queueCard.addView(qTop);

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setProgress(0);
        LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 36);
        pbLp.setMargins(0, 14, 0, 10);
        queueCard.addView(progressBar, pbLp);

        cancelBtn = makeSmallButton("CANCEL CURRENT JOB", "#DC2626");
        cancelBtn.setVisibility(View.GONE);
        cancelBtn.setOnClickListener(v -> {
            cancelRequested = true;
            updateQueue("Cancelling after current frame...", progressBar.getProgress(), true);
        });
        queueCard.addView(cancelBtn);
        root.addView(queueCard);

        photoPanel = new LinearLayout(this);
        photoPanel.setOrientation(LinearLayout.VERTICAL);
        photoPanel.setPadding(0, 20, 0, 0);

        LinearLayout pPickRow = new LinearLayout(this);
        pPickRow.setOrientation(LinearLayout.HORIZONTAL);

        LinearLayout pSrcCard = makeCard();
        pSrcPreview = makeThumbView();
        pSrcCard.addView(pSrcPreview);
        pSrcLabel = makeLabel("1. Source Face\n(Tap to select)");
        pSrcCard.addView(pSrcLabel);
        pSrcCard.setOnClickListener(v -> pickFile("image/*", REQ_PHOTO_SRC));
        LinearLayout.LayoutParams c1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        c1.setMargins(0, 0, 12, 0);
        pPickRow.addView(pSrcCard, c1);

        LinearLayout pDstCard = makeCard();
        pDstPreview = makeThumbView();
        pDstCard.addView(pDstPreview);
        pDstLabel = makeLabel("2. Target Photo\n(Tap to select)");
        pDstCard.addView(pDstLabel);
        pDstCard.setOnClickListener(v -> pickFile("image/*", REQ_PHOTO_DST));
        LinearLayout.LayoutParams c2 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        c2.setMargins(12, 0, 0, 0);
        pPickRow.addView(pDstCard, c2);

        photoPanel.addView(pPickRow);

        pRunBtn = makePrimaryButton("SWAP PHOTO FACE", "#2563EB");
        pRunBtn.setOnClickListener(v -> startPhotoSwap());
        photoPanel.addView(pRunBtn);

        LinearLayout pResCard = makeCard();
        TextView resTitle = makeLabel("Swapped Result Preview");
        resTitle.setTypeface(Typeface.DEFAULT_BOLD);
        pResCard.addView(resTitle);

        pResultPreview = new ImageView(this);
        pResultPreview.setScaleType(ImageView.ScaleType.FIT_CENTER);
        pResultPreview.setBackgroundColor(Color.parseColor("#E5E7EB"));
        LinearLayout.LayoutParams resLp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 680);
        resLp.setMargins(0, 16, 0, 16);
        pResCard.addView(pResultPreview, resLp);

        pSaveBtn = makePrimaryButton("SAVE RESULT IMAGE (PNG)", "#059669");
        pSaveBtn.setEnabled(false);
        pSaveBtn.setOnClickListener(v -> {
            if (swappedPhotoResult == null) return;
            Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
            i.setType("image/png");
            i.putExtra(Intent.EXTRA_TITLE, "faceswap_" + System.currentTimeMillis() + ".png");
            startActivityForResult(i, REQ_PHOTO_SAVE);
        });
        pResCard.addView(pSaveBtn);
        photoPanel.addView(pResCard);

        root.addView(photoPanel);

        videoPanel = new LinearLayout(this);
        videoPanel.setOrientation(LinearLayout.VERTICAL);
        videoPanel.setPadding(0, 20, 0, 0);
        videoPanel.setVisibility(View.GONE);

        LinearLayout vSrcCard = makeCard();
        LinearLayout vSrcRow = new LinearLayout(this);
        vSrcRow.setOrientation(LinearLayout.HORIZONTAL);
        vSrcRow.setGravity(Gravity.CENTER_VERTICAL);

        vSrcPreview = new ImageView(this);
        vSrcPreview.setScaleType(ImageView.ScaleType.CENTER_CROP);
        vSrcPreview.setBackgroundColor(Color.parseColor("#E5E7EB"));
        vSrcRow.addView(vSrcPreview, new LinearLayout.LayoutParams(160, 160));

        vSrcLabel = new TextView(this);
        vSrcLabel.setText("1. Reference Face Photo\nTap here to choose face image");
        vSrcLabel.setTextSize(14f);
        vSrcLabel.setTextColor(Color.parseColor("#111827"));
        vSrcLabel.setPadding(24, 0, 0, 0);
        vSrcRow.addView(vSrcLabel, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        vSrcCard.addView(vSrcRow);
        vSrcCard.setOnClickListener(v -> pickFile("image/*", REQ_VIDEO_SRC));
        videoPanel.addView(vSrcCard);

        LinearLayout vDstCard = makeCard();
        vDstLabel = new TextView(this);
        vDstLabel.setText("2. Target Video\nTap here to choose MP4 / video file");
        vDstLabel.setTextSize(14f);
        vDstLabel.setTextColor(Color.parseColor("#111827"));
        vDstCard.addView(vDstLabel);
        vDstCard.setOnClickListener(v -> pickFile("video/*", REQ_VIDEO_DST));
        videoPanel.addView(vDstCard);

        LinearLayout vOptCard = makeCard();
        TextView resLbl = new TextView(this);
        resLbl.setText("Output Video Resolution");
        resLbl.setTypeface(Typeface.DEFAULT_BOLD);
        resLbl.setTextColor(Color.parseColor("#374151"));
        vOptCard.addView(resLbl);

        vResSpinner = new Spinner(this);
        vResSpinner.setAdapter(new ArrayAdapter<>(this,
                android.R.layout.simple_spinner_dropdown_item,
                new String[]{"480p (Fastest)", "720p (Balanced)", "1080p (High Quality)"}));
        vResSpinner.setSelection(1);
        vOptCard.addView(vResSpinner);
        videoPanel.addView(vOptCard);

        vRunBtn = makePrimaryButton("START VIDEO SWAP QUEUE", "#2563EB");
        vRunBtn.setOnClickListener(v -> startVideoSwap());
        videoPanel.addView(vRunBtn);

        vSaveBtn = makePrimaryButton("SAVE SWAPPED VIDEO (MP4)", "#059669");
        vSaveBtn.setEnabled(false);
        vSaveBtn.setOnClickListener(v -> {
            if (swappedVideoResult == null || !swappedVideoResult.exists()) return;
            Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
            i.setType("video/mp4");
            i.putExtra(Intent.EXTRA_TITLE, "faceswap_" + System.currentTimeMillis() + ".mp4");
            startActivityForResult(i, REQ_VIDEO_SAVE);
        });
        videoPanel.addView(vSaveBtn);

        root.addView(videoPanel);

        tabPhotoBtn.setOnClickListener(v -> switchTab(true));
        tabVideoBtn.setOnClickListener(v -> switchTab(false));
        switchTab(true);

        setContentView(scroll);
    }

    private void switchTab(boolean showPhoto) {
        photoPanel.setVisibility(showPhoto ? View.VISIBLE : View.GONE);
        videoPanel.setVisibility(showPhoto ? View.GONE : View.VISIBLE);
        styleTab(tabPhotoBtn, showPhoto);
        styleTab(tabVideoBtn, !showPhoto);
    }

    private void styleTab(Button btn, boolean active) {
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(20f);
        bg.setColor(Color.parseColor(active ? "#2563EB" : "#E5E7EB"));
        btn.setBackground(bg);
        btn.setTextColor(active ? Color.WHITE : Color.parseColor("#374151"));
    }

    private LinearLayout makeCard() {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(28, 28, 28, 28);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(Color.WHITE);
        bg.setCornerRadius(24f);
        bg.setStroke(2, Color.parseColor("#E5E7EB"));
        card.setBackground(bg);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 0, 0, 20);
        card.setLayoutParams(lp);
        return card;
    }

    private ImageView makeThumbView() {
        ImageView iv = new ImageView(this);
        iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
        iv.setBackgroundColor(Color.parseColor("#E5E7EB"));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 300);
        lp.setMargins(0, 0, 0, 14);
        iv.setLayoutParams(lp);
        return iv;
    }

    private TextView makeLabel(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextSize(13f);
        tv.setGravity(Gravity.CENTER);
        tv.setTextColor(Color.parseColor("#1F2937"));
        return tv;
    }

    private Button makePrimaryButton(String text, String hexColor) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(Color.WHITE);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(20f);
        bg.setColor(Color.parseColor(hexColor));
        b.setBackground(bg);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 130);
        lp.setMargins(0, 8, 0, 16);
        b.setLayoutParams(lp);
        return b;
    }

    private Button makeSmallButton(String text, String hexColor) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextSize(11f);
        b.setTextColor(Color.WHITE);
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(16f);
        bg.setColor(Color.parseColor(hexColor));
        b.setBackground(bg);
        return b;
    }

    private void pickFile(String mime, int reqCode) {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.setType(mime);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        startActivityForResult(i, reqCode);
    }

    @Override
    protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();

        try {
            switch (req) {
                case REQ_PHOTO_SRC:
                    pSrcUri = uri;
                    pSrcPreview.setImageBitmap(loadScaledBitmap(uri, 512));
                    pSrcLabel.setText("Source: " + getFileName(uri));
                    break;
                case REQ_PHOTO_DST:
                    pDstUri = uri;
                    pDstPreview.setImageBitmap(loadScaledBitmap(uri, 512));
                    pDstLabel.setText("Target: " + getFileName(uri));
                    break;
                case REQ_PHOTO_SAVE:
                    if (swappedPhotoResult != null) {
                        try (OutputStream out = getContentResolver().openOutputStream(uri)) {
                            swappedPhotoResult.compress(Bitmap.CompressFormat.PNG, 100, out);
                        }
                        updateQueue("Photo saved successfully!", 100, false);
                    }
                    break;
                case REQ_VIDEO_SRC:
                    vSrcUri = uri;
                    vSrcPreview.setImageBitmap(loadScaledBitmap(uri, 300));
                    vSrcLabel.setText("1. Reference Face\n" + getFileName(uri));
                    break;
                case REQ_VIDEO_DST:
                    vDstUri = uri;
                    MediaMetadataRetriever mmr = new MediaMetadataRetriever();
                    mmr.setDataSource(this, uri);
                    long ms = Long.parseLong(mmr.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION));
                    mmr.release();
                    vDstLabel.setText("2. Target Video: " + getFileName(uri) + "\nDuration: " + (ms / 1000.0) + "s (~" + ((ms * 15 + 999) / 1000) + " frames)");
                    break;
                case REQ_VIDEO_SAVE:
                    if (swappedVideoResult != null && swappedVideoResult.exists()) {
                        try (InputStream in = new FileInputStream(swappedVideoResult);
                             OutputStream out = getContentResolver().openOutputStream(uri)) {
                            byte[] buf = new byte[65536];
                            int n;
                            while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
                        }
                        updateQueue("Video MP4 saved successfully!", 100, false);
                    }
                    break;
                case REQ_MODEL_ARC:
                    copyUriToInternalModel(uri, "w600k_r500k.onnx");
                    break;
                case REQ_MODEL_SWAP:
                    copyUriToInternalModel(uri, "inswapper_128.onnx");
                    break;
            }
        } catch (Exception e) {
            updateQueue("Error: " + e.getMessage(), 0, false);
        }
    }

    private void copyUriToInternalModel(Uri uri, String targetName) {
        updateQueue("Importing " + targetName + "...", 50, false);
        new Thread(() -> {
            try {
                File outFile = new File(getFilesDir(), targetName);
                try (InputStream in = getContentResolver().openInputStream(uri);
                     OutputStream out = new FileOutputStream(outFile)) {
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
                }
                runOnUiThread(() -> {
                    updateQueue("Imported " + targetName, 100, false);
                    checkModels();
                });
            } catch (Exception e) {
                updateQueue("Failed importing model: " + e.getMessage(), 0, false);
            }
        }).start();
    }

    private File resolveModelFile(String filename) {
        File internal = new File(getFilesDir(), filename);
        if (internal.exists() && internal.length() > 1024 * 1024) return internal;

        File downloads = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
        File dlFile = new File(downloads, filename);
        if (dlFile.exists() && dlFile.length() > 1024 * 1024) return dlFile;

        return null;
    }

    private void checkModels() {
        File arc = resolveModelFile("w600k_r500k.onnx");
        File swap = resolveModelFile("inswapper_128.onnx");
        if (arc != null && swap != null) {
            modelStatusText.setText("AI Models Ready (ArcFace + InSwapper-128 found)");
            modelStatusText.setTextColor(Color.parseColor("#065F46"));
        } else {
            String missing = (arc == null ? "w600k_r500k.onnx " : "") + (swap == null ? "inswapper_128.onnx" : "");
            modelStatusText.setText("Missing AI Models: " + missing + "\nPlace in Downloads or tap buttons below to load.");
            modelStatusText.setTextColor(Color.parseColor("#B45309"));
        }
    }

    private synchronized void ensureModelsLoaded() throws Exception {
        if (arcSession != null && swapSession != null) return;
        File arc = resolveModelFile("w600k_r500k.onnx");
        File swap = resolveModelFile("inswapper_128.onnx");
        if (arc == null || swap == null) {
            throw new Exception("Missing w600k_r500k.onnx or inswapper_128.onnx. Load them at the top first.");
        }
        if (ortEnv == null) ortEnv = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        if (arcSession == null) arcSession = ortEnv.createSession(arc.getAbsolutePath(), opts);
        if (swapSession == null) swapSession = ortEnv.createSession(swap.getAbsolutePath(), opts);
    }

    private void updateQueue(String status, int percent, boolean running) {
        runOnUiThread(() -> {
            queueStatusText.setText(status);
            queuePercentText.setText(percent + "%");
            progressBar.setProgress(percent);
            cancelBtn.setVisibility(running ? View.VISIBLE : View.GONE);
            pRunBtn.setEnabled(!running);
            vRunBtn.setEnabled(!running);
        });
    }

    private void startPhotoSwap() {
        if (isRunning) return;
        if (pSrcUri == null || pDstUri == null) {
            updateQueue("Please select both Source Face and Target Photo first.", 0, false);
            return;
        }
        isRunning = true;
        cancelRequested = false;
        pSaveBtn.setEnabled(false);

        new Thread(() -> {
            try {
                updateQueue("Loading AI neural models...", 15, true);
                ensureModelsLoaded();

                updateQueue("Extracting source face identity...", 40, true);
                Bitmap srcBmp = loadScaledBitmap(pSrcUri, 1280);
                float[] sourceEmbedding = extractFaceEmbedding(srcBmp);
                srcBmp.recycle();

                updateQueue("Synthesizing swapped face...", 70, true);
                Bitmap dstBmp = loadScaledBitmap(pDstUri, 1600);
                Bitmap result = swapFaceOnBitmap(dstBmp, sourceEmbedding);
                dstBmp.recycle();

                swappedPhotoResult = result;
                runOnUiThread(() -> {
                    pResultPreview.setImageBitmap(result);
                    pSaveBtn.setEnabled(true);
                });
                updateQueue("Photo swap complete! Tap Save Result Image.", 100, false);
            } catch (Exception e) {
                updateQueue("Photo swap failed: " + e.getMessage(), 0, false);
            } finally {
                isRunning = false;
            }
        }).start();
    }

    private void startVideoSwap() {
        if (isRunning) return;
        if (vSrcUri == null || vDstUri == null) {
            updateQueue("Please select both Reference Face and Target Video first.", 0, false);
            return;
        }
        int selectedIdx = vResSpinner.getSelectedItemPosition();
        int targetHeight = new int[]{480, 720, 1080}[selectedIdx];

        isRunning = true;
        cancelRequested = false;
        vSaveBtn.setEnabled(false);

        new Thread(() -> {
            try {
                updateQueue("Loading AI neural models...", 5, true);
                ensureModelsLoaded();

                updateQueue("Encoding reference face identity...", 10, true);
                Bitmap srcBmp = loadScaledBitmap(vSrcUri, 1280);
                float[] sourceEmbedding = extractFaceEmbedding(srcBmp);
                srcBmp.recycle();

                processVideoFrames(sourceEmbedding, targetHeight);

                if (cancelRequested) {
                    updateQueue("Video swap job cancelled.", 0, false);
                } else {
                    runOnUiThread(() -> vSaveBtn.setEnabled(true));
                    updateQueue("Video swap complete! Tap Save Swapped Video.", 100, false);
                }
            } catch (Exception e) {
                updateQueue("Video swap failed: " + e.getMessage(), 0, false);
            } finally {
                isRunning = false;
            }
        }).start();
    }

    private void processVideoFrames(float[] sourceEmbedding, int height) throws Exception {
        MediaMetadataRetriever retriever = new MediaMetadataRetriever();
        retriever.setDataSource(this, vDstUri);
        long duration = Long.parseLong(retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION));
        Bitmap first = retriever.getFrameAtTime(0);

        int h = height;
        int w = Math.max(2, ((int) ((double) first.getWidth() * h / first.getHeight())) & ~1);
        if (w > 1920) {
            h = (h * 1920 / w) & ~1;
            w = 1920;
        }
        first.recycle();

        File tmp = new File(getCacheDir(), "result_ai.mp4");
        swappedVideoResult = null;
        if (tmp.exists()) tmp.delete();

        MediaFormat fmt = MediaFormat.createVideoFormat("video/avc", w, h);
        fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible);
        fmt.setInteger(MediaFormat.KEY_BIT_RATE, h <= 480 ? 1200000 : h <= 720 ? 2500000 : 4500000);
        fmt.setInteger(MediaFormat.KEY_FRAME_RATE, 15);
        fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2);

        MediaCodec codec = MediaCodec.createEncoderByType("video/avc");
        codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        codec.start();

        MediaMuxer mux = new MediaMuxer(tmp.toString(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
        int track = -1;
        boolean started = false, done = false;
        long frame = 0;
        long total = Math.max(1, (duration * 15 + 999) / 1000);
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        int[] pixels = new int[w * h];

        try {
            while (!done) {
                if (cancelRequested) break;

                if (frame <= total) {
                    int ix = codec.dequeueInputBuffer(10000);
                    if (ix >= 0) {
                        if (frame == total) {
                            codec.queueInputBuffer(ix, 0, 0, frame * 1000000 / 15, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                        } else {
                            Bitmap raw = retriever.getFrameAtTime(frame * 1000000 / 15, MediaMetadataRetriever.OPTION_CLOSEST);
                            if (raw == null) throw new Exception("Frame unavailable at " + frame);

                            Bitmap scaled = Bitmap.createScaledBitmap(raw, w, h, true);
                            raw.recycle();

                            Bitmap swapped = swapFaceOnBitmap(scaled, sourceEmbedding);
                            scaled.recycle();

                            swapped.getPixels(pixels, 0, w, 0, 0, w, h);
                            swapped.recycle();

                            Image im = codec.getInputImage(ix);
                            if (im == null) throw new Exception("Encoder does not expose YUV planes");
                            Image.Plane[] ps = im.getPlanes();
                            for (int y = 0; y < h; y++) {
                                for (int x = 0; x < w; x++) {
                                    int p = pixels[y * w + x], r = (p >> 16) & 255, g = (p >> 8) & 255, b = p & 255;
                                    putYuv(ps[0], x, y, ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16);
                                    if ((x % 2 == 0) && (y % 2 == 0)) {
                                        putYuv(ps[1], x / 2, y / 2, ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128);
                                        putYuv(ps[2], x / 2, y / 2, ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128);
                                    }
                                }
                            }
                            codec.queueInputBuffer(ix, 0, w * h * 3 / 2, frame * 1000000 / 15, 0);
                            int pct = (int) Math.min(99, (frame * 100) / total);
                            updateQueue("Queue: Frame " + frame + " / " + total, pct, true);
                        }
                        frame++;
                    }
                }

                int o = codec.dequeueOutputBuffer(info, 10000);
                if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    track = mux.addTrack(codec.getOutputFormat());
                    mux.start();
                    started = true;
                } else if (o >= 0) {
                    if (info.size > 0 && (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                        ByteBuffer buf = codec.getOutputBuffer(o);
                        buf.position(info.offset);
                        buf.limit(info.offset + info.size);
                        mux.writeSampleData(track, buf, info);
                    }
                    done = (info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0;
                    codec.releaseOutputBuffer(o, false);
                }
            }
        } finally {
            codec.stop();
            codec.release();
            if (started) mux.stop();
            mux.release();
            retriever.release();
        }
        if (!cancelRequested) swappedVideoResult = tmp;
    }

    private void putYuv(Image.Plane p, int x, int y, int v) {
        p.getBuffer().put(y * p.getRowStride() + x * p.getPixelStride(), (byte) Math.max(0, Math.min(255, v)));
    }

    private float[][] getFiveLandmarks(Face face) {
        FaceLandmark le = face.getLandmark(FaceLandmark.LEFT_EYE);
        FaceLandmark re = face.getLandmark(FaceLandmark.RIGHT_EYE);
        FaceLandmark nose = face.getLandmark(FaceLandmark.NOSE_BASE);
        FaceLandmark lm = face.getLandmark(FaceLandmark.MOUTH_LEFT);
        FaceLandmark rm = face.getLandmark(FaceLandmark.MOUTH_RIGHT);
        if (le == null || re == null || nose == null || lm == null || rm == null) return null;

        return new float[][]{
                {re.getPosition().x, re.getPosition().y},
                {le.getPosition().x, le.getPosition().y},
                {nose.getPosition().x, nose.getPosition().y},
                {rm.getPosition().x, rm.getPosition().y},
                {lm.getPosition().x, lm.getPosition().y}
        };
    }

    private float[] extractFaceEmbedding(Bitmap bmp) throws Exception {
        List<Face> faces = Tasks.await(mlDetector.process(InputImage.fromBitmap(bmp, 0)));
        if (faces.isEmpty()) throw new Exception("No face detected in source photo");

        float[][] pts = getFiveLandmarks(faces.get(0));
        if (pts == null) throw new Exception("Could not detect clear eyes/nose/mouth on source face");

        Matrix M = estimateSimilarityTransform(pts, ARCFACE_REF_112);
        Bitmap aligned = Bitmap.createBitmap(112, 112, Bitmap.Config.ARGB_8888);
        new Canvas(aligned).drawBitmap(bmp, M, new Paint(Paint.FILTER_BITMAP_FLAG));

        float[] inputData = bitmapToNCHW(aligned, 112, 112, 127.5f, 127.5f, false);
        aligned.recycle();

        String inName = arcSession.getInputNames().iterator().next();
        OnnxTensor tensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(inputData), new long[]{1, 3, 112, 112});
        try (OrtSession.Result res = arcSession.run(Collections.singletonMap(inName, tensor))) {
            float[][] out = (float[][]) res.get(0).getValue();
            float[] emb = out[0];
            double norm = 0;
            for (float v : emb) norm += v * v;
            norm = Math.sqrt(norm) + 1e-10;
            for (int i = 0; i < emb.length; i++) emb[i] = (float) (emb[i] / norm);
            return emb;
        } finally {
            tensor.close();
        }
    }

    private Bitmap swapFaceOnBitmap(Bitmap target, float[] sourceEmbedding) throws Exception {
        Bitmap mutable = target.copy(Bitmap.Config.ARGB_8888, true);
        List<Face> faces = Tasks.await(mlDetector.process(InputImage.fromBitmap(mutable, 0)));
        if (faces.isEmpty()) return mutable;

        Face face = faces.get(0);
        float[][] pts = getFiveLandmarks(face);
        if (pts == null) return mutable;

        Matrix M = estimateSimilarityTransform(pts, INSWAPPER_REF_128);
        Matrix invM = new Matrix();
        if (!M.invert(invM)) return mutable;

        Bitmap crop128 = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888);
        new Canvas(crop128).drawBitmap(mutable, M, new Paint(Paint.FILTER_BITMAP_FLAG));

        float[] imgTensorData = bitmapToNCHW(crop128, 128, 128, 0f, 255.0f, true);
        crop128.recycle();

        OnnxTensor imgTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(imgTensorData), new long[]{1, 3, 128, 128});
        OnnxTensor embTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(sourceEmbedding), new long[]{1, sourceEmbedding.length});

        Map<String, OnnxTensor> inputs = new HashMap<>();
        for (String name : swapSession.getInputNames()) {
            long[] shape = ((TensorInfo) swapSession.getInputInfo().get(name).getInfo()).getShape();
            if (shape.length == 4) inputs.put(name, imgTensor);
            else inputs.put(name, embTensor);
        }

        Bitmap swapped128;
        try (OrtSession.Result res = swapSession.run(inputs)) {
            float[][][][] out = (float[][][][]) res.get(0).getValue();
            swapped128 = nchwToBitmap(out[0], 128, 128);
        } finally {
            imgTensor.close();
            embTensor.close();
        }

        Bitmap featheredPatch = applySoftMask(swapped128);
        swapped128.recycle();

        Canvas canvas = new Canvas(mutable);
        Paint blendPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
        canvas.drawBitmap(featheredPatch, invM, blendPaint);
        featheredPatch.recycle();

        return mutable;
    }

    private Bitmap applySoftMask(Bitmap patch128) {
        Bitmap out = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888);
        int[] px = new int[128 * 128];
        patch128.getPixels(px, 0, 128, 0, 0, 128, 128);

        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 128; x++) {
                float dx = Math.min(x, 127 - x) / 14.0f;
                float dy = Math.min(y, 127 - y) / 14.0f;
                float alphaFactor = Math.max(0f, Math.min(1f, Math.min(dx, dy)));
                alphaFactor = alphaFactor * alphaFactor * (3f - 2f * alphaFactor);
                int a = (int) (alphaFactor * 255f);
                px[y * 128 + x] = (a << 24) | (px[y * 128 + x] & 0x00FFFFFF);
            }
        }
        out.setPixels(px, 0, 128, 0, 0, 128, 128);
        return out;
    }

    private Matrix estimateSimilarityTransform(float[][] src, float[][] dst) {
        int n = src.length;
        float srcMeanX = 0, srcMeanY = 0, dstMeanX = 0, dstMeanY = 0;
        for (int i = 0; i < n; i++) {
            srcMeanX += src[i][0];
            srcMeanY += src[i][1];
            dstMeanX += dst[i][0];
            dstMeanY += dst[i][1];
        }
        srcMeanX /= n;
        srcMeanY /= n;
        dstMeanX /= n;
        dstMeanY /= n;

        float srcVar = 0, a = 0, b = 0;
        for (int i = 0; i < n; i++) {
            float sx = src[i][0] - srcMeanX;
            float sy = src[i][1] - srcMeanY;
            float dx = dst[i][0] - dstMeanX;
            float dy = dst[i][1] - dstMeanY;
            srcVar += sx * sx + sy * sy;
            a += sx * dx + sy * dy;
            b += sx * dy - sy * dx;
        }
        a /= (srcVar + 1e-8f);
        b /= (srcVar + 1e-8f);

        float tx = dstMeanX - (a * srcMeanX - b * srcMeanY);
        float ty = dstMeanY - (b * srcMeanX + a * srcMeanY);

        Matrix m = new Matrix();
        m.setValues(new float[]{
                a, -b, tx,
                b,  a, ty,
                0,  0, 1
        });
        return m;
    }

    private float[] bitmapToNCHW(Bitmap bmp, int w, int h, float mean, float std, boolean rgbOrder) {
        int[] px = new int[w * h];
        bmp.getPixels(px, 0, w, 0, 0, w, h);
        float[] data = new float[3 * w * h];
        int area = w * h;
        for (int i = 0; i < area; i++) {
            int p = px[i];
            float r = ((p >> 16) & 255);
            float g = ((p >> 8) & 255);
            float b = (p & 255);
            if (rgbOrder) {
                data[i] = (r - mean) / std;
                data[area + i] = (g - mean) / std;
                data[2 * area + i] = (b - mean) / std;
            } else {
                data[i] = (b - mean) / std;
                data[area + i] = (g - mean) / std;
                data[2 * area + i] = (r - mean) / std;
            }
        }
        return data;
    }

    private Bitmap nchwToBitmap(float[][][] chw, int w, int h) {
        int[] px = new int[w * h];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int r = Math.max(0, Math.min(255, (int) (chw[0][y][x] * 255f)));
                int g = Math.max(0, Math.min(255, (int) (chw[1][y][x] * 255f)));
                int b = Math.max(0, Math.min(255, (int) (chw[2][y][x] * 255f)));
                px[y * w + x] = (0xFF << 24) | (r << 16) | (g << 8) | b;
            }
        }
        Bitmap bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        bmp.setPixels(px, 0, w, 0, 0, w, h);
        return bmp;
    }

    private Bitmap loadScaledBitmap(Uri uri, int maxDim) throws Exception {
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inJustDecodeBounds = true;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            BitmapFactory.decodeStream(in, null, opts);
        }
        int scale = 1;
        while (opts.outWidth / scale > maxDim || opts.outHeight / scale > maxDim) scale *= 2;

        BitmapFactory.Options loadOpts = new BitmapFactory.Options();
        loadOpts.inSampleSize = scale;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            return BitmapFactory.decodeStream(in, null, loadOpts);
        }
    }

    private String getFileName(Uri uri) {
        String name = "Selected file";
        try (Cursor cursor = getContentResolver().query(uri, null, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                int idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) name = cursor.getString(idx);
            }
        } catch (Exception ignored) {}
        return name;
    }
}
