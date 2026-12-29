#![cfg(test)]

use ailoop::{Tool, ailoop_tool};

/// Lists files.
///     ls -la
#[ailoop_tool]
async fn listing() {}

#[test]
fn doc_comment_loses_only_the_space_after_the_slashes() {
    assert_eq!(Listing.definition().description, "Lists files.\n    ls -la");
}
