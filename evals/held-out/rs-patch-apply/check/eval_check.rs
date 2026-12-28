use patch_apply::apply_unified_diff;

#[test]
fn applies_multi_hunk_with_line_shift_and_omitted_count() {
    let orig = "l1\nl2\nl3\nl4\nl5\nl6\n";
    let patch = "\
--- a/file.txt
+++ b/file.txt
@@ -1,2 +1,4 @@
 l1
+inserted_a
+inserted_b
 l2
@@ -5 +7,2 @@
-l5
+L5_NEW
+l5_extra
";
    let got = apply_unified_diff(orig, patch).unwrap();
    assert_eq!(got, "l1\ninserted_a\ninserted_b\nl2\nl3\nl4\nL5_NEW\nl5_extra\nl6\n");
}

#[test]
fn rejects_context_or_deletion_mismatch_strictly() {
    let orig = "a\nb\nc\n";
    let bad_ctx = "@@ -1,3 +1,3 @@\n WRONG\n-b\n+B\n c\n";
    assert!(apply_unified_diff(orig, bad_ctx).is_err());

    let bad_del = "@@ -1,3 +1,3 @@\n a\n-WRONG\n+B\n c\n";
    assert!(apply_unified_diff(orig, bad_del).is_err());
}

#[test]
fn inserts_into_empty_file() {
    let patch = "@@ -0,0 +1,2 @@\n+first\n+second\n";
    assert_eq!(apply_unified_diff("", patch).unwrap(), "first\nsecond\n");
}
