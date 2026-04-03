use anyhow::Result;
use opencv::calib3d;
use opencv::{
    core::{self, Vector},
    features2d::{self, BFMatcher, DescriptorMatcherTrait, ORB},
    highgui, imgproc,
    prelude::*,
    videoio,
};
use std::env;
fn create_camera_matrix(fx: f64, fy: f64, cx: f64, cy: f64) -> Result<Mat> {
    let row0 = [fx, 0.0, cx];
    let row1 = [0.0, fy, cy];
    let row2 = [0.0, 0.0, 1.0];
    let rows: [&[f64]; 3] = [&row0[..], &row1[..], &row2[..]];
    Ok(core::Mat::from_slice_2d(&rows)?)
}

fn find_se3_transform(
    k_matrix: &core::Mat,
    prev_keypoints: &Vector<core::KeyPoint>,
    curr_keypoints: &Vector<core::KeyPoint>,
    matches: &Vector<core::DMatch>,
) -> Result<(core::Mat, core::Mat)> {
    let mut prev_points = Vector::<core::Point2f>::new();
    let mut curr_points = Vector::<core::Point2f>::new();

    for m in matches.iter() {
        let prev_kp = prev_keypoints.get(m.train_idx as usize)?;
        let curr_kp = curr_keypoints.get(m.query_idx as usize)?;
        prev_points.push(prev_kp.pt());
        curr_points.push(curr_kp.pt());
    }

    let mut mask = core::Mat::default();
    let essential_mat = calib3d::find_essential_mat(
        &prev_points,
        &curr_points,
        k_matrix,
        calib3d::RANSAC,
        0.999,
        1.0,
        400,
        &mut mask,
    )?;

    let fx = *k_matrix.at_2d::<f64>(0, 0)?;
    // TODO: is this ok?
    //let fy = *k_matrix.at_2d::<f64>(1, 1)?;
    let cx = *k_matrix.at_2d::<f64>(0, 2)?;
    let cy = *k_matrix.at_2d::<f64>(1, 2)?;

    let focal = fx;
    let pp = core::Point2d::new(cx, cy);

    let mut rmat = core::Mat::default();
    let mut tvec = core::Mat::default();
    calib3d::recover_pose(
        &essential_mat,
        &prev_points,
        &curr_points,
        &mut rmat,
        &mut tvec,
        focal,
        pp,
        &mut mask,
    )?;

    Ok((rmat, tvec))
}

fn main() -> Result<()> {
    let video_source = "../../test/test.mp4";
    let current_path = env::current_dir()?;
    println!("Current path: {:?}", current_path);

    let mut cam = videoio::VideoCapture::from_file(video_source, videoio::CAP_ANY)?;

    if !videoio::VideoCapture::is_opened(&cam)? {
        anyhow::bail!("Unable to open video source: {}", video_source);
    }

    let mut orb = ORB::create(
        100,                                     // nfeatures
        1.1f32,                                  // scaleFactor
        8,                                       // nlevels
        40,                                      // edgeThreshold
        0,                                       // firstLevel
        2,                                       // WTA_K
        features2d::ORB_ScoreType::HARRIS_SCORE, // scoreType
        31,                                      // patchSize
        15,                                      // fastThreshold
    )?;

    let mut matcher = BFMatcher::create(core::NORM_HAMMING, true)?;

    let window_name = "ORB Feature Matching (Frame N vs N-1)";
    highgui::named_window(window_name, highgui::WINDOW_AUTOSIZE)?;

    let mut prev_descriptors = core::Mat::default();
    let mut is_first_frame = true;
    let mut prev_keypoints = Vector::<core::KeyPoint>::new();

    loop {
        let mut frame = core::Mat::default();
        if !cam.read(&mut frame)? || frame.size()?.width == 0 {
            break;
        }

        let mut gray = core::Mat::default();
        imgproc::cvt_color(&frame, &mut gray, imgproc::COLOR_BGR2GRAY, 0)?;

        let mut keypoints = Vector::<core::KeyPoint>::new();
        let mut descriptors = core::Mat::default();
        let mask = core::Mat::default();

        orb.detect_and_compute(&gray, &mask, &mut keypoints, &mut descriptors, false)?;

        let mut output_img = core::Mat::default();

        frame.copy_to(&mut output_img)?;

        if !is_first_frame && !prev_descriptors.empty() && !descriptors.empty() {
            let mut matches = Vector::<core::DMatch>::new();

            DescriptorMatcherTrait::clear(&mut matcher)?;

            let mut train_descriptors_vec = Vector::<core::Mat>::new();
            train_descriptors_vec.push(prev_descriptors.clone());
            matcher.add(&train_descriptors_vec)?;

            matcher.match_(&descriptors, &mut matches, &mask)?;

            let mut matches_vec: Vec<core::DMatch> = matches.to_vec();
            matches_vec.sort_by(|a, b| a.distance.partial_cmp(&b.distance).unwrap());
            let k_matrix = create_camera_matrix(320.0, 320.0, 320.0, 240.0)?;

            if !is_first_frame && !prev_descriptors.empty() && !descriptors.empty() {
                if let Ok((rotation, translation)) = find_se3_transform(
                    &k_matrix,
                    &prev_keypoints,
                    &keypoints,
                    &matches_vec.clone().into(),
                ) {
                    println!("prev_kpts {}", prev_keypoints.len());
                    println!("Rotation: {:?}, Translation: {:?}", rotation, translation);
                } else {
                    println!("skip frame");
                }
            }

            let mut matched_indices = vec![false; keypoints.len()];
            for m in matches_vec.iter() {
                if (m.query_idx as usize) < matched_indices.len() {
                    matched_indices[m.query_idx as usize] = true;
                }
            }

            let mut matched_kps = Vector::<core::KeyPoint>::new();
            let mut unmatched_kps = Vector::<core::KeyPoint>::new();

            for (i, kp) in keypoints.iter().enumerate() {
                if matched_indices[i] {
                    matched_kps.push(kp);
                } else {
                    unmatched_kps.push(kp);
                }
            }

            features2d::draw_keypoints(
                &output_img.clone(),
                &unmatched_kps,
                &mut output_img,
                core::Scalar::new(0.0, 0.0, 255.0, 0.0), // Red (BGR)
                features2d::DrawMatchesFlags::DRAW_OVER_OUTIMG,
            )?;

            features2d::draw_keypoints(
                &output_img.clone(),
                &matched_kps,
                &mut output_img,
                core::Scalar::new(0.0, 255.0, 0.0, 0.0), // Green (BGR)
                features2d::DrawMatchesFlags::DRAW_OVER_OUTIMG,
            )?;

            let text = format!(
                "Matched: {} | Unmatched: {}",
                matched_kps.len(),
                unmatched_kps.len()
            );
            imgproc::put_text(
                &mut output_img,
                &text,
                core::Point::new(10, 30),
                imgproc::FONT_HERSHEY_SIMPLEX,
                0.7,
                core::Scalar::new(255.0, 255.0, 255.0, 0.0), // White text
                2,
                imgproc::LINE_8,
                false,
            )?;
        } else {
            features2d::draw_keypoints(
                &frame,
                &keypoints,
                &mut output_img,
                core::Scalar::new(0.0, 0.0, 255.0, 0.0),
                features2d::DrawMatchesFlags::DEFAULT,
            )?;
        }

        highgui::imshow(window_name, &output_img)?;

        let key = highgui::wait_key(10)?;
        if key == 113 || key == 27 {
            // 'q' or ESC
            break;
        }

        prev_descriptors = descriptors.clone();
        is_first_frame = false;
        prev_keypoints = keypoints.clone();
    }

    Ok(())
}
