//! Behaviour tests for everything that needs no camera, model or radio.
use crate::approach::{Approach, Spot, Walks};
use crate::audio::join;
use crate::distance::{read_max_distance, write_max_distance};
use crate::hands::{Hand, Sign, Turn, inside, read};
use crate::img::{Border, Img, invert, rotation_matrix, similarity, warp};
use crate::models::{Face, decode_yunet, nms};
use crate::onnx_patch::patch;
use crate::store::{FaceDb, valid_name};
use crate::tracker::{News, Seen, Tracker};
use crate::vision::{Pose, View, crop_face};
use std::fs;

// ---------- names: the phone app checks these, the Pi must too ----------
#[test]
fn names_that_escape_the_faces_folder_are_rejected() {
    for bad in ["", ".", "..", "../x", "a/b", "a\\b", "a b", "a\0", ".gizli"] {
        assert!(!valid_name(bad), "{bad:?}");
    }
    for good in ["Gülşen", "mehmet", "Ali_2", "Çağrı-Can"] {
        assert!(valid_name(good), "{good:?}");
    }
}

// ---------- distance.json ----------
#[test]
fn distance_defaults_and_validates() {
    let d = tempfile::tempdir().unwrap();
    assert_eq!(read_max_distance(d.path()), 3.0);
    assert_eq!(write_max_distance(d.path(), "4.5").unwrap(), 4.5);
    assert_eq!(read_max_distance(d.path()), 4.5);
    for bad in ["0.4", "10.1", "abc", "nan", "inf"] {
        assert!(write_max_distance(d.path(), bad).is_err(), "{bad}");
    }
    assert_eq!(read_max_distance(d.path()), 4.5);
    fs::write(d.path().join("distance.json"), r#"{"max_distance_m": 99}"#).unwrap();
    assert_eq!(read_max_distance(d.path()), 3.0);
}

// ---------- faces.json ----------
fn db_with(d: &std::path::Path, json: &str) -> FaceDb {
    fs::write(d.join("faces.json"), json).unwrap();
    FaceDb::open(d).unwrap()
}

#[test]
fn identify_finds_the_closest_person_above_the_threshold() {
    let d = tempfile::tempdir().unwrap();
    let mut db = db_with(d.path(), r#"{"Gülşen": [[1.0, 0.0], [0.6, 0.8]], "Can": [[0.0, 1.0]]}"#);
    assert_eq!(db.identify(&[1.0, 0.0]).as_deref(), Some("Gülşen"));
    assert_eq!(db.identify(&[0.0, 1.0]).as_deref(), Some("Can"));
    assert_eq!(db.identify(&[-1.0, 0.0]), None);
    assert_eq!(db.identify(&[0.0, -1.0]), None);
}

#[test]
fn rename_by_the_other_process_is_seen_without_restart() {
    let d = tempfile::tempdir().unwrap();
    let mut db = db_with(d.path(), r#"{"Ali": [[1.0, 0.0]]}"#);
    fs::write(d.path().join("faces.json"), r#"{"Veli": [[1.0, 0.0]]}"#).unwrap();
    assert_eq!(db.identify(&[1.0, 0.0]).as_deref(), Some("Veli"));
}

#[test]
fn a_broken_file_keeps_the_old_faces() {
    let d = tempfile::tempdir().unwrap();
    let mut db = db_with(d.path(), r#"{"Ali": [[1.0, 0.0]]}"#);
    fs::write(d.path().join("faces.json"), "{yarım").unwrap();
    assert_eq!(db.identify(&[1.0, 0.0]).as_deref(), Some("Ali"));
}

#[test]
fn rename_and_delete_move_photos_and_voice() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path();
    let mut db = db_with(p, r#"{"Ali": [[1.0, 0.0]], "Can": [[0.0, 1.0]]}"#);
    fs::create_dir_all(p.join("faces/Ali")).unwrap();
    fs::create_dir_all(p.join("sounds")).unwrap();
    fs::write(p.join("faces/Ali/1.jpg"), "x").unwrap();
    fs::write(p.join("sounds/name_Ali.wav"), "x").unwrap();
    assert!(!db.rename("Ali", "Can").unwrap(), "must not overwrite someone");
    assert!(db.rename("Ali", "Veli").unwrap());
    assert!(p.join("faces/Veli/1.jpg").exists() && p.join("sounds/name_Veli.wav").exists());
    let detail = FaceDb::open(p).unwrap().detail();
    assert_eq!(
        detail.to_string(),
        r#"[{"has_voice":false,"name":"Can","photos":1},{"has_voice":true,"name":"Veli","photos":1}]"#
    );
    assert!(db.delete("Veli").unwrap());
    assert!(!p.join("faces/Veli").exists() && !p.join("sounds/name_Veli.wav").exists());
    assert!(!db.delete("Veli").unwrap());
}

#[test]
fn delete_dotdot_does_not_touch_the_app_folder() {
    let d = tempfile::tempdir().unwrap();
    let mut db = db_with(d.path(), "{}");
    fs::create_dir_all(d.path().join("faces")).unwrap();
    assert!(db.delete("..").is_err());
    assert!(d.path().join("faces.json").exists());
}

// ---------- tracker ----------
const HAPPY: [f64; 7] = [90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0];
const FLAT: [f64; 7] = [20.0, 20.0, 20.0, 10.0, 10.0, 10.0, 10.0];
const SAD: [f64; 7] = [0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0];

fn seen(name: Option<&str>, x: f64, area: f64) -> Seen {
    Seen { name: name.map(Into::into), bbox: [x, 0.0, 0.1, 0.1], area, approach: Approach::No, sign: None }
}
fn spoken(t: &mut Tracker, now: f64, faces: Vec<Seen>, p: [f64; 7]) -> Vec<String> {
    let out = t.scan(now, faces, |_| Some(p));
    t.mark_spoken(&out.pending);
    let what = |news: News| news.sound().unwrap_or("-");
    out.pending.iter().map(|a| format!("{}:{}", a.name.as_deref().unwrap_or("?"), what(a.news))).collect()
}

#[test]
fn an_emotion_is_announced_once_after_two_scans() {
    let mut t = Tracker::default();
    assert!(spoken(&mut t, 1.0, vec![seen(Some("Ali"), 0.1, 1.0)], HAPPY).is_empty());
    assert_eq!(spoken(&mut t, 2.0, vec![seen(Some("Ali"), 0.1, 1.0)], HAPPY), ["Ali:happy"]);
    assert!(spoken(&mut t, 3.0, vec![seen(Some("Ali"), 0.1, 1.0)], HAPPY).is_empty());
}

#[test]
fn an_unspoken_announcement_is_offered_again() {
    let mut t = Tracker::default();
    t.scan(1.0, vec![seen(None, 0.1, 1.0)], |_| Some(HAPPY));
    assert_eq!(t.scan(2.0, vec![seen(None, 0.1, 1.0)], |_| Some(HAPPY)).pending.len(), 1);
    assert_eq!(t.scan(3.0, vec![seen(None, 0.1, 1.0)], |_| Some(HAPPY)).pending.len(), 1);
}

#[test]
fn a_change_is_smoothed_then_announced() {
    let mut t = Tracker::default();
    for i in 0..3 {
        spoken(&mut t, i as f64, vec![seen(Some("Ali"), 0.1, 1.0)], HAPPY);
    }
    // EMA after one sad scan: happy 45, sad 50 -> candidate; confirmed on the second.
    assert!(spoken(&mut t, 3.0, vec![seen(Some("Ali"), 0.1, 1.0)], SAD).is_empty());
    assert_eq!(spoken(&mut t, 4.0, vec![seen(Some("Ali"), 0.1, 1.0)], SAD), ["Ali:sad"]);
}

#[test]
fn only_the_largest_of_two_same_named_faces_keeps_the_name() {
    let mut t = Tracker::default();
    let two = || vec![seen(Some("Ali"), 0.1, 1.0), seen(Some("Ali"), 0.5, 9.0)];
    t.scan(1.0, two(), |_| Some(HAPPY));
    let out = t.scan(2.0, two(), |_| Some(HAPPY));
    let names: Vec<_> = out.live.iter().map(|l| l.person.clone()).collect();
    assert_eq!(names, [None, Some("Ali".to_string())]);
}

#[test]
fn a_person_is_forgotten_after_eight_seconds_away() {
    let mut t = Tracker::default();
    for i in 0..2 {
        spoken(&mut t, i as f64, vec![seen(Some("Ali"), 0.1, 1.0)], HAPPY);
    }
    assert!(spoken(&mut t, 10.0, vec![seen(Some("Ali"), 0.1, 1.0)], HAPPY).is_empty());
    assert_eq!(spoken(&mut t, 11.0, vec![seen(Some("Ali"), 0.1, 1.0)], HAPPY), ["Ali:happy"]);
}

#[test]
fn a_person_with_an_unsure_mood_is_announced_once_without_it() {
    let mut t = Tracker::default();
    let mut said = vec![];
    for i in 0..8 {
        said.extend(spoken(&mut t, i as f64, vec![seen(Some("Ali"), 0.1, 1.0)], FLAT));
    }
    assert_eq!(said, ["Ali:-"]);
    // The mood follows as soon as it is sure.
    for i in 8..12 {
        said.extend(spoken(&mut t, i as f64, vec![seen(Some("Ali"), 0.1, 1.0)], HAPPY));
    }
    assert_eq!(said, ["Ali:-", "Ali:happy"]);
}

#[test]
fn nobody_is_left_out_when_only_one_mood_is_sure() {
    let mut t = Tracker::default();
    let mut said = vec![];
    for i in 0..8 {
        let two = vec![seen(Some("Ali"), 0.1, 9.0), seen(Some("Can"), 0.6, 1.0)];
        let out = t.scan(i as f64, two, |face| Some(if face == 0 { HAPPY } else { FLAT }));
        t.mark_spoken(&out.pending);
        said.extend(out.pending.iter().map(|a| (a.name.clone().unwrap(), a.news)));
    }
    assert_eq!(said, [("Ali".to_string(), News::Mood(Some("happy"))), ("Can".to_string(), News::Mood(None))]);
}

#[test]
fn a_known_person_is_not_called_unknown_after_a_missed_scan() {
    let mut t = Tracker::default();
    let mut said = vec![];
    for i in 0..8 {
        let faces = if i % 2 == 0 { vec![seen(Some("Ali"), 0.1, 1.0)] } else { vec![] };
        said.extend(spoken(&mut t, i as f64, faces, HAPPY));
    }
    assert_eq!(said, ["Ali:happy"]);
}

#[test]
fn someone_already_announced_is_not_repeated_when_the_mood_gets_unsure() {
    let mut t = Tracker::default();
    let mut said = vec![];
    for i in 0..12 {
        let p = if i < 4 { HAPPY } else { FLAT };
        said.extend(spoken(&mut t, i as f64, vec![seen(Some("Ali"), 0.1, 1.0)], p));
    }
    assert_eq!(said, ["Ali:happy"]);
}

// ---------- somebody is coming ----------
const SCAN: f64 = 0.6;

fn spot(name: Option<&str>, x: f64, metres: f64) -> Spot {
    Spot { name: name.map(Into::into), bbox: [x, 0.5, 0.1, 0.1], metres, pose: Pose::default() }
}

/// In which scan (from 0) one person at these distances is first seen to be coming.
fn coming_at(metres: &[f64]) -> Option<usize> {
    let mut walks = Walks::default();
    metres
        .iter()
        .enumerate()
        .position(|(i, m)| walks.update(i as f64 * SCAN, vec![spot(None, 0.5, *m)])[0].0 == Approach::Yes)
}

#[test]
fn walks_recorded_on_the_glasses_are_noticed_on_the_way() {
    for (metres, scan) in [
        (&[3.8, 2.7, 2.4][..], 2),
        (&[2.8, 2.4, 2.2], 2),
        (&[3.5, 2.5, 2.0], 2),
        (&[3.0, 2.5, 2.2, 1.9, 1.6], 2),
        (&[2.9, 2.2, 2.1, 1.9, 1.8, 1.5], 2),
        (&[2.9, 2.8, 2.2, 1.9, 1.6], 2),
        (&[3.8, 2.8, 2.7, 2.5, 2.2, 1.9], 2),
        (&[2.2, 1.9, 1.8, 1.6], 3),
        (&[2.2, 2.0, 1.9, 1.9, 1.6], 4),
    ] {
        assert_eq!(coming_at(metres), Some(scan), "{metres:?}");
    }
}

#[test]
fn standing_wobbling_leaving_or_being_close_is_not_coming() {
    for metres in [
        &[2.0; 12][..],
        &[3.5, 3.4, 3.5, 3.6, 3.4, 3.5, 3.4, 3.5],
        &[1.4, 2.1, 1.8, 2.1],
        &[1.5, 2.0, 2.5, 3.0, 3.5],
        &[0.5, 0.3, 0.5, 0.5, 0.6, 0.4, 0.6],
        &[1.3, 1.1, 0.8, 0.6], // leaning in during a talk
        &[4.0, 3.2, 3.2, 3.2], // one bad measurement
    ] {
        assert_eq!(coming_at(metres), None, "{metres:?}");
    }
}

#[test]
fn a_missed_scan_or_a_late_name_does_not_hide_that_someone_is_coming() {
    let mut walks = Walks::default();
    let mut at = |t: f64, name: Option<&str>, metres| walks.update(t, vec![spot(name, 0.5, metres)])[0].0;
    at(0.0, None, 4.0);
    at(1.2, None, 3.0);
    assert_eq!(at(1.8, Some("Ali"), 2.4), Approach::Yes);
    // Another person in the same place starts from the beginning.
    assert_eq!(at(2.4, Some("Can"), 1.8), Approach::No);
}

#[test]
fn only_the_one_who_walks_is_coming_even_when_the_head_turns() {
    let mut walks = Walks::default();
    let mut last = vec![];
    for (i, walker) in [3.6, 3.0, 2.4, 1.8].into_iter().enumerate() {
        let turn = i as f64 * 0.15;
        last = walks.update(i as f64 * SCAN, vec![spot(None, 0.1 + turn, 1.5), spot(None, 0.3 + turn, walker)]);
    }
    assert_eq!(last, [(Approach::No, None), (Approach::Yes, None)]);
}

fn walk(t: &mut Tracker, steps: &[(Option<&str>, Approach)]) -> Vec<String> {
    let at = |(name, approach): &(Option<&str>, Approach)| Seen { approach: *approach, ..seen(*name, 0.1, 1.0) };
    steps.iter().enumerate().map(|(i, s)| spoken(t, i as f64, vec![at(s)], HAPPY).join(" ")).collect()
}

#[test]
fn coming_is_said_once_and_before_the_mood() {
    use Approach::{Maybe, No, Yes};
    let ali = Some("Ali");
    let said = walk(&mut Tracker::default(), &[(ali, No), (ali, Maybe), (ali, Yes), (ali, Yes), (ali, No), (ali, Yes)]);
    assert_eq!(said, ["", "", "Ali:geliyor", "Ali:happy", "", ""]);
    // Whoever only took one step gets the mood a scan later.
    assert_eq!(walk(&mut Tracker::default(), &[(ali, No), (ali, Maybe), (ali, No)]), ["", "", "Ali:happy"]);
}

#[test]
fn coming_does_not_repeat_a_mood_that_was_already_said() {
    use Approach::{Maybe, No, Yes};
    let ali = Some("Ali");
    let said = walk(&mut Tracker::default(), &[(ali, No), (ali, No), (ali, Maybe), (ali, Yes), (ali, No), (ali, No)]);
    assert_eq!(said, ["", "Ali:happy", "", "Ali:geliyor", "", ""]);
}

#[test]
fn someone_coming_who_stays_unknown_is_said_after_four_scans() {
    use Approach::{Maybe, No, Yes};
    let said = walk(&mut Tracker::default(), &[(None, No), (None, Maybe), (None, Yes), (None, Yes), (None, Yes)]);
    assert_eq!(said, ["", "", "", "?:geliyor", "?:happy"]);
    // A name that shows up on the way needs its second scan, then it is used.
    let ali = Some("Ali");
    let said = walk(&mut Tracker::default(), &[(None, No), (None, Maybe), (ali, Yes), (ali, Yes)]);
    assert_eq!(said, ["", "", "", "Ali:geliyor"]);
}

#[test]
fn the_sentence_starts_with_who_is_coming() {
    let mut t = Tracker::default();
    let faces = || vec![seen(Some("Can"), 0.1, 1.0), Seen { approach: Approach::Yes, ..seen(Some("Semih"), 0.6, 1.0) }];
    t.scan(0.0, faces(), |_| Some(HAPPY));
    let pending = t.scan(1.0, faces(), |_| Some(HAPPY)).pending;
    assert_eq!(crate::sentence(&pending, |_| true), ["name_Semih", "geliyor", "name_Can", "happy"]);
}

// ---------- hand signs ----------
// The 21 points (x, y) of each hand, in hundredths, measured on photos of ten people.
#[rustfmt::skip]
mod hand_shapes {
    pub const WAVING: &[[i16; 42]] = &[
        [-392, -126, -331, -136, -275, -170, -233, -203, -192, -216, -288, -259, -255, -314, -238, -350, -225, -382, -317, -279, -285, -345, -266, -387, -250, -423, -350, -283, -328, -348, -312, -388, -296, -421, -389, -277, -387, -329, -382, -361, -374, -392],
    ];
    pub const OK: &[[i16; 42]] = &[
        [203, 195, 173, 165, 148, 132, 133, 105, 138, 83, 187, 72, 170, 45, 152, 56, 145, 76, 215, 67, 223, 13, 228, -20, 235, -50, 239, 76, 257, 33, 265, 5, 273, -19, 261, 95, 287, 69, 301, 50, 312, 32],
    ];
    pub const CHIN: &[[i16; 42]] = &[
        [33, 245, 49, 184, 40, 140, 19, 115, -6, 111, 27, 102, -8, 66, -20, 77, -19, 92, -8, 116, -41, 84, -41, 102, -32, 119, -38, 139, -62, 115, -57, 131, -46, 145, -62, 167, -75, 144, -68, 155, -58, 168],
    ];
    pub const MOUTH: &[[i16; 42]] = &[
        [84, 157, 102, 112, 97, 61, 80, 22, 60, -7, 63, 52, 10, 9, -21, -13, -46, -28, 43, 71, -13, 22, -47, -3, -72, -21, 23, 92, -27, 45, -59, 18, -81, -1, 6, 115, -32, 76, -54, 53, -72, 33],
        [-102, 201, -126, 153, -121, 97, -110, 54, -110, 21, -71, 80, -44, 47, -25, 23, -11, 6, -45, 96, -16, 63, -2, 40, 10, 21, -24, 115, 2, 82, 19, 64, 32, 51, -6, 135, 18, 105, 30, 93, 40, 84],
    ];
    pub const FACE: &[[i16; 42]] = &[
        [97, 90, 126, 33, 146, -23, 153, -72, 156, -109, 85, -31, 29, -86, 0, -113, -24, -135, 51, -8, -9, -68, -37, -99, -55, -119, 24, 14, -27, -44, -51, -73, -65, -93, 4, 33, -33, -16, -52, -44, -63, -67],
    ];
    pub const LIPS: &[[i16; 42]] = &[
        [-69, 221, -24, 200, 11, 170, 38, 151, 68, 136, -27, 104, -17, 56, -7, 23, 0, -3, -45, 108, 22, 103, 47, 137, 50, 167, -55, 123, 13, 135, 19, 170, 10, 193, -58, 143, -8, 152, 0, 175, -5, 189],
    ];
    pub const PHONE: &[[i16; 42]] = &[
        [268, 380, 219, 391, 187, 427, 173, 466, 169, 500, 175, 428, 141, 473, 127, 505, 119, 532, 202, 444, 172, 509, 160, 546, 153, 574, 233, 458, 210, 526, 199, 565, 191, 595, 266, 470, 245, 524, 233, 556, 223, 584],
        [-159, 116, -120, 109, -93, 78, -79, 49, -59, 28, -116, 30, -105, -2, -92, -18, -79, -26, -129, 18, -114, -23, -91, -40, -71, -45, -145, 8, -127, -35, -98, -46, -76, -43, -163, 2, -146, -33, -124, -37, -107, -28],
    ];
    pub const THUMBS_UP: &[[i16; 42]] = &[
        [-306, 247, -273, 193, -228, 133, -209, 84, -214, 43, -213, 139, -133, 161, -154, 172, -183, 166, -220, 175, -137, 198, -161, 203, -190, 196, -226, 214, -151, 229, -173, 233, -199, 226, -231, 251, -170, 260, -189, 261, -213, 256],
        [365, 211, 337, 159, 294, 103, 273, 59, 279, 20, 287, 102, 203, 118, 224, 134, 252, 131, 295, 139, 207, 158, 234, 168, 262, 161, 300, 177, 222, 190, 245, 196, 271, 190, 303, 213, 240, 221, 259, 224, 283, 220],
    ];
    pub const DRINKING: &[[i16; 42]] = &[
        [-161, 48, -132, 10, -115, -23, -109, -40, -110, -46, -169, -39, -133, -19, -119, -3, -113, 5, -185, -17, -133, 15, -117, 26, -110, 31, -190, 9, -138, 37, -122, 41, -114, 42, -187, 34, -147, 50, -129, 51, -119, 50],
    ];
    pub const GLASSES: &[[i16; 42]] = &[
        [-213, -11, -172, -22, -140, -54, -119, -78, -93, -94, -165, -96, -142, -124, -118, -119, -100, -104, -179, -104, -146, -137, -118, -120, -103, -97, -193, -109, -152, -135, -129, -107, -123, -78, -207, -110, -167, -119, -148, -99, -144, -77],
    ];
}
use hand_shapes::*;

fn hands(shapes: &[[i16; 42]]) -> Vec<Hand> {
    let hand = |s: &[i16; 42]| std::array::from_fn(|i| [s[2 * i] as f64 / 100.0, s[2 * i + 1] as f64 / 100.0]);
    shapes.iter().map(hand).collect()
}

#[test]
fn signs_are_read_from_real_hands() {
    for (shapes, sign) in [
        (WAVING, Sign::Waving),
        (OK, Sign::Ok),
        (CHIN, Sign::Chin),
        (MOUTH, Sign::Mouth),
        (FACE, Sign::Face),
        (LIPS, Sign::Lips),
    ] {
        assert_eq!(read(&hands(shapes)), Some(sign));
        // The other hand makes the same sign.
        let mirrored: Vec<Hand> = hands(shapes).iter().map(|h| h.map(|[x, y]| [-x, y])).collect();
        assert_eq!(read(&mirrored), Some(sign), "mirrored");
    }
}

#[test]
fn phones_cups_glasses_and_thumbs_are_not_signs() {
    assert_eq!(read(&[]), None);
    for (name, shapes) in [("phone", PHONE), ("cup", DRINKING), ("glasses", GLASSES), ("thumbs", THUMBS_UP)] {
        assert_eq!(read(&hands(shapes)), None, "{name}");
    }
}

#[test]
fn an_open_hand_hanging_down_or_far_too_large_is_not_waving() {
    let wave = hands(WAVING)[0];
    assert_eq!(read(&[wave.map(|[x, y]| [x, -y])]), None);
    assert_eq!(read(&[wave.map(|[x, y]| [x, y + 5.0])]), None); // next to the body
    assert_eq!(read(&[wave.map(|[x, y]| [x * 3.0, y * 3.0])]), None);
}

#[test]
fn hands_are_looked_for_in_every_scan_only_after_one_was_there() {
    let mut turn = Turn::default();
    turn.found = true;
    assert_eq!([turn.next(), turn.next(), turn.next(), turn.next()], [true, false, true, false]);
    assert!(turn.next());
    turn.found = true;
    assert_eq!([turn.next(), turn.next(), turn.next()], [true, false, true]);
}

#[test]
fn distance_to_an_area_is_negative_outside() {
    let square = || [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [1.0, 1.0], [1.0, 0.0]].into_iter();
    assert!((inside([1.0, 0.5], square()) - 0.5).abs() < 1e-9);
    assert!((inside([3.0, 1.0], square()) + 1.0).abs() < 1e-9);
    assert!((inside([5.0, 6.0], square()) + 5.0).abs() < 1e-9);
}

#[test]
fn every_sign_has_a_voice() {
    for sign in Sign::ALL {
        assert!(crate::tts::PHRASES.contains(&(sign.sound(), sign.turkish())), "{sign:?}");
    }
}

fn signs(t: &mut Tracker, from: f64, name: &str, signs: &[Option<Sign>]) -> Vec<String> {
    let at = |sign: &Option<Sign>| Seen { sign: *sign, ..seen(Some(name), 0.1, 1.0) };
    let mut scan = |(i, s)| spoken(t, from + i as f64 * SCAN, vec![at(s)], HAPPY).join(" ");
    signs.iter().enumerate().map(&mut scan).collect()
}

#[test]
fn a_sign_is_said_once_after_two_scans_and_before_the_mood() {
    let wave = Some(Sign::Waving);
    let mut t = Tracker::default();
    assert_eq!(signs(&mut t, 0.0, "Ali", &[wave; 5]), ["", "Ali:sign_waving", "", "Ali:happy", ""]);
    // One scan without it is only a missed hand; later it is news again.
    assert_eq!(signs(&mut t, 3.0, "Ali", &[None, wave, wave]), ["", "", ""]);
    assert_eq!(signs(&mut t, 5.0, "Ali", &[None; 9]).concat(), "");
    assert_eq!(signs(&mut t, 10.4, "Ali", &[wave, wave]), ["", "Ali:sign_waving"]);
    // A hand that is seen only once is not enough.
    assert_eq!(signs(&mut Tracker::default(), 0.0, "Ali", &[wave, None, None]), ["", "", "Ali:happy"]);
}

#[test]
fn a_sign_waits_for_its_turn_but_not_long() {
    let wave = |sign| vec![Seen { sign, ..seen(Some("Ali"), 0.1, 1.0) }];
    let mut t = Tracker::default();
    let mut news = |time, sign| -> Vec<News> {
        t.scan(time, wave(sign), |_| Some(HAPPY)).pending.iter().map(|a| a.news).collect()
    };
    // Nothing is marked as spoken: the speaker is still busy.
    assert_eq!(news(0.0, Some(Sign::Waving)), []);
    assert_eq!(news(0.6, Some(Sign::Waving)), [News::Sign(Sign::Waving)]);
    assert_eq!(news(1.2, None), [News::Sign(Sign::Waving)]);
    assert_eq!(news(2.4, None), [News::Sign(Sign::Waving)]);
    assert_eq!(news(3.0, None), []);
    assert_eq!(news(3.6, None), [News::Mood(Some("happy"))]);
}

#[test]
fn no_mood_is_read_from_a_covered_face() {
    let mut t = Tracker::default();
    let said = signs(&mut t, 0.0, "Ali", &[Some(Sign::Mouth); 8]);
    assert_eq!(said.concat(), "Ali:sign_mouth");
    let out = t.scan(5.0, vec![Seen { sign: Some(Sign::Face), ..seen(Some("Ali"), 0.1, 1.0) }], |_| None);
    assert_eq!((out.live[0].emotion, out.live[0].sign), (None, Some(Sign::Face)));
}

#[test]
fn someone_who_covers_the_whole_face_is_remembered() {
    let mut walks = Walks::default();
    walks.update(0.0, vec![spot(Some("Ali"), 0.2, 2.0), spot(None, 0.7, 2.0)]);
    // Ali's face is gone, the other person is still there.
    assert_eq!(walks.update(0.6, vec![spot(None, 0.7, 2.0)]).len(), 1);
    let hidden = walks.hidden(0.6, |_| true);
    assert_eq!(hidden.iter().map(|s| s.name.as_deref()).collect::<Vec<_>>(), [Some("Ali")]);
    // For as long as the hands are there, but not after they are gone.
    for i in 2..9 {
        walks.update(i as f64 * SCAN, vec![]);
        walks.hidden(i as f64 * SCAN, |s| s.name.is_some());
    }
    assert_eq!(walks.hidden(9.0 * SCAN, |_| false).len(), 0);
    walks.update(9.0 * SCAN + 2.0, vec![]);
    assert_eq!(walks.hidden(9.0 * SCAN + 2.0, |_| true).len(), 0);
}

// ---------- audio ----------
#[test]
fn join_trims_silence_and_adds_lead_gap_and_tail() {
    let clip = |n: usize| {
        let mut v = vec![0i16; 1000];
        v.extend(vec![5000; n]);
        v.extend(vec![0; 1000]);
        v
    };
    let out = join(&[(1000, clip(500)), (1000, clip(300))], 0.8);
    // lead 800, clip 500+2*40 pad (minus one sample at the end), gap 150, tail 200
    assert!((out.len() as i64 - (800 + 580 + 150 + 380 + 200)).abs() <= 2, "{}", out.len());
    assert!(out[..800].iter().all(|s| s.abs() <= 20) && out[..800].iter().any(|s| *s != 0));
}

#[test]
fn join_resamples_to_the_first_rate() {
    let out = join(&[(1000, vec![5000; 100]), (2000, vec![5000; 200])], 0.0);
    assert!((out.len() as i64 - (100 + 150 + 100 + 200)).abs() <= 2, "{}", out.len());
}

// ---------- geometry ----------
fn dot(w: usize, h: usize, x: usize, y: usize) -> Img {
    let mut i = Img::new(w, h);
    i.data[(y * w + x) * 3] = 255;
    i
}
fn brightest(i: &Img) -> (usize, usize) {
    let p = (0..i.w * i.h).max_by_key(|p| i.data[p * 3]).unwrap();
    (p % i.w, p / i.w)
}

#[test]
fn rotate90_turns_clockwise() {
    let r = dot(4, 3, 0, 0).rotate90(1);
    assert_eq!((r.w, r.h, brightest(&r)), (3, 4, (2, 0)));
    assert_eq!(brightest(&dot(4, 3, 0, 0).rotate90(2)), (3, 2));
    assert_eq!(brightest(&dot(4, 3, 0, 0).rotate90(3)), (0, 3));
}

#[test]
fn halving_averages_like_opencv() {
    let mut i = Img::new(4, 2);
    for (p, v) in [0u8, 100, 10, 30, 100, 200, 50, 70].iter().enumerate() {
        i.data[p * 3] = *v;
    }
    let r = i.resize(2, 1);
    assert_eq!((r.data[0], r.data[3]), (100, 40));
}

#[test]
fn warp_with_opencv_rotation_matrix() {
    // cv2.getRotationMatrix2D((2,2), 90, 1) maps (3,2) to (2,1).
    let m = rotation_matrix(2.0, 2.0, 90.0);
    let out = warp(&dot(5, 5, 3, 2), invert(m), 5, 5, Border::Zero);
    assert_eq!(brightest(&out), (2, 1));
}

#[test]
fn similarity_recovers_a_known_transform() {
    let src = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [5.0, 3.0]];
    let dst = src.map(|[x, y]: [f64; 2]| [2.0 * -y + 7.0, 2.0 * x - 1.0]);
    let m = similarity(&src, &dst);
    for (a, b) in m.iter().zip([0.0, -2.0, 7.0, 2.0, 0.0, -1.0]) {
        assert!((a - b).abs() < 1e-9, "{m:?}");
    }
}

// ---------- YuNet ----------
#[test]
fn yunet_decoding_matches_opencv_formula() {
    // 32x32 input: strides 8/16/32 give 16/4/1 cells. Put one face in stride-16 cell (col 1, row 0).
    let mut out = [16usize, 4, 1].map(|n| (vec![0f32; n], vec![0f32; n], vec![0f32; n * 4], vec![0f32; n * 10]));
    let (cls, obj, bbox, kps) = &mut out[1];
    cls[1] = 0.81;
    obj[1] = 1.0;
    bbox[4..8].copy_from_slice(&[0.5, 0.5, 0.0, 0.0]);
    kps[10..12].copy_from_slice(&[0.25, 0.5]);
    let faces = decode_yunet(&out, 32, 32, 0.7);
    assert_eq!(faces.len(), 1);
    let f = &faces[0];
    assert!((f.score - 0.9).abs() < 1e-6);
    assert_eq!(f.bbox, [16.0, 0.0, 16.0, 16.0]);
    assert_eq!(f.marks[0], [20.0, 8.0]);
}

fn face(x: f32, score: f32) -> Face {
    Face { bbox: [x, 0.0, 100.0, 100.0], marks: [[0.0; 2]; 5], score }
}

#[test]
fn nms_keeps_the_best_of_overlapping_faces() {
    let kept = nms(vec![face(0.0, 0.8), face(5.0, 0.9), face(300.0, 0.7)], 0.3);
    assert_eq!(kept.iter().map(|f| f.score).collect::<Vec<_>>(), [0.9, 0.7]);
}

// ---------- camera rotation ----------
#[test]
fn a_view_turned_by_90_is_an_exact_quarter_turn() {
    let mut img = Img::new(64, 48);
    for (i, v) in img.data.iter_mut().enumerate() {
        *v = (i * 7 % 251) as u8;
    }
    // Views turn counter-clockwise, rotate90 clockwise.
    for (angle, turns) in [(90, 3), (180, 2), (270, 1)] {
        let (view, want) = (View::new(&img, angle, usize::MAX).img, img.rotate90(turns));
        assert_eq!((view.w, view.h), (want.w, want.h));
        assert!(view.data.iter().zip(&want.data).all(|(a, b)| a.abs_diff(*b) <= 1), "{angle}");
    }
}

#[test]
fn a_diagonal_view_maps_back_to_the_picture_and_keeps_its_size_limit() {
    let mut img = Img::new(320, 180);
    img.fill_rect(248, 28, 253, 33, [255, 255, 255]); // center 250, 30
    let view = View::new(&img, 45, 320 * 180);
    assert!(view.img.w * view.img.h <= 321 * 181);
    let (x, y) = brightest(&view.img);
    let (x, y) = crate::img::apply(view.back, x as f64, y as f64);
    assert!((x - 250.0).hypot(y - 30.0) < 4.0, "{x} {y}");
}

#[test]
fn the_crop_puts_the_chin_down_whatever_the_rotation() {
    for angle in [0.0, 45.0, 90.0, 180.0, -90.0, -135.0] {
        // Turning a picture by `angle` levels the face, so in the picture "down" is turned by -angle.
        let (sin, cos) = f64::to_radians(angle).sin_cos();
        let (x, y) = (200.0 - sin * 40.0, 200.0 + cos * 40.0);
        let mut frame = Img::new(400, 400);
        frame.fill_rect(x as i32 - 3, y as i32 - 3, x as i32 + 4, y as i32 + 4, [255; 3]);
        let pose = Pose { cx: 200.0, cy: 200.0, w: 80.0, h: 100.0, angle, ..Default::default() };
        let crop = crop_face(&frame, &pose).unwrap();
        let (bx, by) = brightest(&crop);
        assert!(crop.h > crop.w, "{angle}: size is measured along the face");
        assert!(bx.abs_diff(crop.w / 2) < 6 && by > crop.h * 3 / 4, "{angle}: {bx} {by}");
    }
}

#[test]
fn a_sideways_face_has_a_sideways_box_and_a_rounded_angle() {
    let p = Pose { cx: 50.0, cy: 50.0, w: 20.0, h: 40.0, angle: -80.0, ..Default::default() };
    assert_eq!(p.bounds(100, 100), [0.3, 0.4, 0.4, 0.2]);
}

#[test]
fn a_tilt_between_two_steps_is_read_from_the_scores() {
    use crate::vision::tilt;
    let with = |around: &[(usize, f32)]| {
        let mut s = [0.0f32; 8];
        around.iter().for_each(|(i, v)| s[*i] = *v);
        s
    };
    assert_eq!(tilt(&with(&[(7, 0.7), (0, 0.9), (1, 0.7)]), 0), 0.0);
    assert_eq!(tilt(&with(&[(7, 0.69), (0, 0.9), (1, 0.7)]), 0), 0.0, "noise");
    let t = tilt(&with(&[(7, 0.5), (0, 0.9), (1, 0.88)]), 0);
    assert!((15.0..=22.5).contains(&t), "{t}");
    let t = tilt(&with(&[(6, 0.5), (7, 0.9), (0, 0.88)]), 7);
    assert!((-30.0..=-22.5).contains(&t), "{t}");
}

#[test]
fn the_mood_crop_is_square() {
    let mut frame = Img::new(400, 400);
    frame.fill_rect(150, 130, 250, 270, [255; 3]);
    let pose = Pose { cx: 200.0, cy: 200.0, w: 100.0, h: 140.0, ..Default::default() };
    let crop = crate::vision::crop_square(&frame, &pose);
    let crop = crop.unwrap();
    assert!(crop.w.abs_diff(140) <= 1 && crop.h.abs_diff(140) <= 1, "{} {}", crop.w, crop.h);
}

#[test]
fn a_tilted_head_does_not_turn_the_camera_but_a_turned_camera_does() {
    use crate::vision::next_angle;
    for (camera, face, want) in [
        (0, -30.0, 0), // only a tilted head
        (0, 34.0, 0),
        (315, -20.0, 315),
        (180, -170.0, 180),
        (0, -80.0, 270),
        (0, 178.0, 180),
        (0, 44.0, 45),
        (315, 5.0, 0),
    ] {
        assert_eq!(next_angle(camera, face), want, "{camera} {face}");
    }
}

// ---------- ONNX patch ----------
#[test]
fn patch_frees_image_size_and_drops_weight_inputs() {
    fn field(n: u8, body: &[u8]) -> Vec<u8> {
        [&[n << 3 | 2, body.len() as u8], body].concat()
    }
    let value = |name: &str, dims: &[u8]| {
        let dims: Vec<u8> = dims.iter().flat_map(|d| field(1, &[8, *d])).collect();
        let tensor = [vec![8, 1], field(2, &dims)].concat();
        [field(1, name.as_bytes()), field(2, &field(1, &tensor))].concat()
    };
    let graph = [
        field(11, &value("data", &[1, 3, 64, 64])),
        field(11, &value("w", &[9])),
        field(12, &value("out", &[1, 64, 4])),
        field(13, &value("mid", &[1, 64])),
    ]
    .concat();
    let model = [vec![8, 6], field(7, &graph)].concat();
    let got = patch(&model, "data", true).unwrap();
    let blank = |name: &str, dims: &[Option<u8>]| {
        let dims: Vec<u8> = dims
            .iter()
            .flat_map(|d| match d {
                Some(d) => field(1, &[8, *d]),
                None => field(1, &[]),
            })
            .collect();
        let tensor = [vec![8, 1], field(2, &dims)].concat();
        [field(1, name.as_bytes()), field(2, &field(1, &tensor))].concat()
    };
    let want_graph = [
        field(11, &blank("data", &[Some(1), Some(3), None, None])),
        field(12, &blank("out", &[Some(1), None, Some(4)])),
    ]
    .concat();
    assert_eq!(got, [vec![8, 6], field(7, &want_graph)].concat());
    assert!(patch(&model[..model.len() - 3], "data", true).is_err());
}

// ---------- phone protocol (commands that touch neither systemd, camera nor Wi-Fi) ----------
#[test]
fn protocol_replies_match_the_phone_app() {
    let d = tempfile::tempdir().unwrap();
    fs::write(d.path().join("faces.json"), r#"{"Ali": [[1.0, 0.0]]}"#).unwrap();
    let ask = |line: &str| crate::bt::handle(d.path(), line);
    assert_eq!(ask("LIST"), r#"OK {"faces":[{"has_voice":false,"name":"Ali","photos":1}]}"#);
    assert_eq!(ask("distance"), "OK 3.0");
    assert_eq!(ask("SETDISTANCE 4"), "OK 4.0");
    assert_eq!(ask("SETDISTANCE 40"), "ERR mesafe 0.5-10.0 m arasında olmalı");
    assert_eq!(ask("BACKUPS"), "OK []");
    assert_eq!(ask("ROLLBACK"), "ERR no backups");
    assert_eq!(ask("ENROLL"), "ERR kullanim: ENROLL <isim>");
    assert_eq!(ask("RENAME Ali"), "ERR kullanim: RENAME <eski> <yeni>");
    assert_eq!(ask("NOPE"), "ERR bilinmeyen komut: NOPE");
}

#[test]
fn only_a_successful_answer_turns_the_pi_off_or_updates_it() {
    use crate::mgmt::Afterwards::{self, *};
    assert_eq!(Afterwards::for_reply("SHUTDOWN", "OK kapatiliyor"), Some(PowerOff));
    assert_eq!(Afterwards::for_reply("update", "OK 62fc8ef"), Some(InstallUpdate));
    for (cmd, reply) in [
        ("SHUTDOWN", "ERR izin yok"),
        ("UPDATE", "ERR Pi Wi-Fi'ye bağlı değil"),
        ("UPDATE", "OK current"),
        ("LIST", "OK SHUTDOWN"),
    ] {
        assert_eq!(Afterwards::for_reply(cmd, reply), None, "{cmd} {reply}");
    }
}

#[test]
fn protocol_rejects_path_tricks_before_doing_anything() {
    let d = tempfile::tempdir().unwrap();
    fs::create_dir_all(d.path().join("faces")).unwrap();
    for line in [
        "DELETE ..",
        "FORGET ..",
        "MOOD_TEST happy ../x",
        "MOOD_TEST xx Ali",
        "ENROLL ../x",
        "ADD_PHOTO ..",
        "RENAME .. a",
        "RENAME a ../b",
        "VOICE ../x",
        "ROLLBACK ..",
    ] {
        assert!(crate::bt::handle(d.path(), line).starts_with("ERR "), "{line}");
    }
    assert!(!d.path().join("backups").exists(), "nothing may run for a bad name");
}

#[test]
fn restoring_a_backup_brings_back_faces_and_photos() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path();
    fs::write(p.join("faces.json"), "{}").unwrap();
    fs::create_dir_all(p.join("faces/Ali")).unwrap();
    fs::write(p.join("faces/Ali/1.jpg"), "eski").unwrap();
    let name = crate::mgmt::backup(p).unwrap();
    fs::write(p.join("faces.json"), "bozuk").unwrap();
    fs::remove_dir_all(p.join("faces/Ali")).unwrap();
    fs::create_dir_all(p.join("faces/Yeni")).unwrap();
    crate::mgmt::restore(p, &name).unwrap();
    assert_eq!(fs::read_to_string(p.join("faces.json")).unwrap(), "{}");
    assert_eq!(fs::read_to_string(p.join("faces/Ali/1.jpg")).unwrap(), "eski");
    assert!(!p.join("faces/Yeni").exists());
}

// ---------- privacy ----------
#[test]
fn the_camera_key_is_random_private_and_stays_the_same() {
    use std::os::unix::fs::PermissionsExt;
    let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let key = crate::store::stream_key(a.path()).unwrap();
    assert_eq!(crate::store::stream_key(a.path()).unwrap(), key);
    assert_ne!(crate::store::stream_key(b.path()).unwrap(), key);
    assert_eq!(fs::metadata(a.path().join("stream.key")).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(fs::read_dir(a.path()).unwrap().count(), 1, "no temporary file may be left");
}

#[test]
fn old_backups_are_dropped() {
    let d = tempfile::tempdir().unwrap();
    for i in 0..14 {
        fs::create_dir_all(d.path().join(format!("backups/faces-20260101-0000{i:02}"))).unwrap();
    }
    fs::create_dir_all(d.path().join("backups/benim")).unwrap(); // not ours
    let newest = crate::mgmt::backup(d.path()).unwrap();
    let left = crate::mgmt::backups(d.path());
    assert_eq!(left.len(), 11);
    assert!(left.contains(&"benim".into()) && left.contains(&newest));
    assert!(left.contains(&"faces-20260101-000013".into()) && !left.contains(&"faces-20260101-000004".into()));
}

#[test]
fn deleted_people_can_be_removed_from_the_backups_too() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path();
    fs::write(p.join("faces.json"), r#"{"Ali": [[1.0]], "Can": [[2.0]], "Ece": [[3.0]]}"#).unwrap();
    for name in ["Ali", "Can", "Ece"] {
        fs::create_dir_all(p.join("faces").join(name)).unwrap();
        fs::write(p.join("faces").join(name).join("1.jpg"), "x").unwrap();
    }
    let backup = p.join("backups").join(crate::mgmt::backup(p).unwrap());
    let mut db = FaceDb::open(p).unwrap();
    db.delete("Can").unwrap();
    db.delete("Ece").unwrap();
    assert_eq!(crate::mgmt::deleted_people(p).unwrap().to_string(), r#"{"names":["Can","Ece"]}"#);
    assert!(backup.join("faces/Can/1.jpg").exists(), "looking must not delete");

    crate::mgmt::forget_deleted(p).unwrap();
    assert_eq!(crate::mgmt::deleted_people(p).unwrap().to_string(), r#"{"names":[]}"#);
    assert_eq!(fs::read_to_string(backup.join("faces.json")).unwrap(), r#"{"Ali":[[1.0]]}"#);
    assert!(backup.join("faces/Ali/1.jpg").exists() && !backup.join("faces/Can").exists());
    assert!(p.join("faces/Ali/1.jpg").exists() && FaceDb::open(p).unwrap().contains("Ali"));
}

// ---------- mood test ----------
#[test]
fn mood_results_count_right_and_sure_readings() {
    let d = tempfile::tempdir().unwrap();
    assert_eq!(crate::moodtest::results(d.path()).unwrap()["tests"], 0);
    let rows = "time,person,expected,measured,confidence\nt,K1,happy,happy,90.0\nt,K1,sad,neutral,40.0\n\
                t,K2,sad,sad,70.5\nt,K2,sad,angry,60.0\n";
    fs::write(d.path().join("mood-tests.csv"), rows).unwrap();
    let r = crate::moodtest::results(d.path()).unwrap();
    assert_eq!([&r["tests"], &r["right"], &r["people"], &r["sure"], &r["sure_right"]], [4, 2, 2, 3, 2]);
    assert_eq!(r["said"]["sad"].to_string(), r#"{"angry":1,"neutral":1,"sad":1}"#);
}

// ---------- HTTP ----------
#[test]
fn an_upside_down_picture_is_turned_with_its_boxes() {
    use crate::stream::{split_angle, turn_box};
    for (angle, want) in [(0, (0, 0)), (180, (2, 0)), (90, (3, 0)), (270, (1, 0)), (315, (0, -45)), (45, (3, -45))] {
        assert_eq!(split_angle(angle), want, "{angle}");
    }
    // The box must land where rotate90 moves the pixels.
    for turns in 0..4 {
        let mut img = Img::new(40, 20);
        img.fill_rect(4, 2, 12, 6, [255; 3]);
        let r = img.rotate90(turns);
        let [x, y, w, h] = turn_box([0.1, 0.1, 0.2, 0.2], turns);
        let (x, y, w, h) = (x * r.w as f64, y * r.h as f64, w * r.w as f64, h * r.h as f64);
        for (i, px) in r.data.chunks_exact(3).enumerate() {
            let (cx, cy) = ((i % r.w) as f64 + 0.5, (i / r.w) as f64 + 0.5);
            let inside = cx > x && cx < x + w && cy > y && cy < y + h;
            assert_eq!(px[0] == 255, inside, "{turns}: {cx} {cy}");
        }
    }
}

#[test]
fn photo_urls_cannot_leave_the_faces_folder() {
    use crate::stream::photo_target;
    let d = tempfile::tempdir().unwrap();
    let ok = photo_target(d.path(), "/faces/G%C3%BCl%C5%9Fen/1.jpg").unwrap();
    assert_eq!((ok.0.as_str(), ok.1.as_deref()), ("Gülşen", Some("1.jpg")));
    assert_eq!(photo_target(d.path(), "/faces/Ali").unwrap().1, None);
    for bad in [
        "/faces/..",
        "/faces/%2e%2e/faces.json",
        "/faces/Ali/..%2f..%2fx.jpg",
        "/faces/Ali/x.png",
        "/faces",
        "/faces/a/b/c.jpg",
    ] {
        assert!(photo_target(d.path(), bad).is_none(), "{bad}");
    }
}

#[test]
fn stream_boxes_get_the_label_of_the_best_matching_scan() {
    use crate::stream::match_labels;
    let a = [0.1, 0.1, 0.2, 0.2];
    let b = [0.6, 0.1, 0.2, 0.2];
    assert_eq!(match_labels(&[b, a, [0.0, 0.8, 0.1, 0.1]], &[a, b]), [Some(1), Some(0), None]);
    // one label is never used twice
    assert_eq!(match_labels(&[[0.12, 0.1, 0.2, 0.2], a], &[a]), [None, Some(0)]);
}

// ---------- camera preview while photos are taken ----------
#[test]
fn the_phone_sees_the_camera_only_while_photos_are_taken() {
    use crate::stream::with_preview;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let get = |path: &str, header: &str| {
        let mut s = TcpStream::connect(addr).unwrap();
        write!(s, "GET {path} HTTP/1.1\r\nHost: pi\r\n{header}\r\n").unwrap();
        let mut reply = String::new();
        s.read_to_string(&mut reply).unwrap();
        reply
    };
    let key = "x-key: gizli\r\n";
    let frame = || Some(("X-Photos: 3/8\r\n".to_string(), b"kare".to_vec()));
    let result = with_preview(Ok(listener), "gizli", frame, || {
        for _ in 0..3 {
            let reply = get("/frame.jpg", key);
            assert!(reply.starts_with("HTTP/1.1 200 OK") && reply.ends_with("\r\n\r\nkare"), "{reply}");
            assert!(reply.contains("\r\nX-Photos: 3/8\r\n"), "{reply}");
        }
        assert!(get("/faces/Ali", key).starts_with("HTTP/1.1 503"), "only the picture is served");
        assert!(get("/frame.jpg?key=gizli", "").starts_with("HTTP/1.1 200"));
        for (path, header) in [("/frame.jpg", ""), ("/frame.jpg", "X-Key: baska\r\n"), ("/frame.jpg?key=", "")] {
            let reply = get(path, header);
            assert!(reply.starts_with("HTTP/1.1 403") && !reply.contains("kare"), "{path} {header}");
        }
        7
    });
    assert_eq!(result, 7);
    // The detector needs the port as soon as the photos are done.
    TcpListener::bind(addr).unwrap();
}

#[test]
fn photos_are_taken_even_if_the_preview_cannot_start() {
    let busy = std::io::Error::from(std::io::ErrorKind::AddrInUse);
    assert_eq!(crate::stream::with_preview(Err(busy), "", || None, || 7), 7);
}

#[test]
fn a_failed_capture_stops_the_preview() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let crash = || crate::stream::with_preview(Ok(listener), "", || None, || panic!("kamera"));
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(crash)).is_err());
}

// ---------- voice ----------
#[test]
fn new_voices_are_quieter_and_start_with_silence() {
    assert_eq!(crate::tts::post_process(10, &[1000, -1000]), [0, 0, 0, 0, 600, -600]);
}
