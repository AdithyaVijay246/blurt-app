//! Destination commands — thin wraps over `blurt_schema::repository::destinations`.
//!
//! Each command is a one-line `#[tauri::command]` delegating to a plain
//! `<name>_impl(state: &AppState, ...)` function. This split exists because
//! `tauri::test`'s mock-app harness crashes at process startup on this dev
//! machine (`STATUS_ENTRYPOINT_NOT_FOUND`, unrelated to this crate's code —
//! see `docs/PROGRESS.md`) — the `_impl` functions are fully testable
//! against a bare `AppState` with no Tauri runtime involved at all.

use tauri::State;

use blurt_schema::repository::destinations;

use crate::commands::parse_uuid;
use crate::dto::{DestinationDto, DestinationKindDto};
use crate::error::CommandResult;
use crate::state::AppState;

/// `sortOrder` is never frontend-settable (reordering is a Module 6 drag
/// concern layered on later) — new destinations sort to the end by current
/// timestamp, a simple monotonic default.
fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock is before the Unix epoch")
        .as_millis() as i64
}

fn create_destination_impl(
    state: &AppState,
    name: String,
    trigger: String,
    kind: DestinationKindDto,
    parent_id: Option<String>,
    is_sensitive: bool,
) -> CommandResult<DestinationDto> {
    let parent_id = parent_id.map(|p| parse_uuid(&p)).transpose()?;
    let guard = state.db.lock().unwrap();
    let db = guard.as_ref().ok_or(crate::error::CommandError::Locked)?;
    let created = destinations::create(
        db.conn(),
        &name,
        &trigger,
        kind.into(),
        parent_id,
        false,
        is_sensitive,
        now_ms(),
    )?;
    Ok(created.into())
}

#[tauri::command]
pub fn create_destination(
    state: State<AppState>,
    name: String,
    trigger: String,
    kind: DestinationKindDto,
    parent_id: Option<String>,
    is_sensitive: bool,
) -> CommandResult<DestinationDto> {
    create_destination_impl(state.inner(), name, trigger, kind, parent_id, is_sensitive)
}

fn get_destination_path_impl(state: &AppState, id: String) -> CommandResult<Vec<DestinationDto>> {
    let id = parse_uuid(&id)?;
    let guard = state.db.lock().unwrap();
    let db = guard.as_ref().ok_or(crate::error::CommandError::Locked)?;
    let chain = destinations::path(db.conn(), id)?;
    Ok(chain.into_iter().map(Into::into).collect())
}

#[tauri::command]
pub fn get_destination_path(state: State<AppState>, id: String) -> CommandResult<Vec<DestinationDto>> {
    get_destination_path_impl(state.inner(), id)
}

fn rename_destination_impl(state: &AppState, id: String, new_name: String) -> CommandResult<()> {
    let id = parse_uuid(&id)?;
    let guard = state.db.lock().unwrap();
    let db = guard.as_ref().ok_or(crate::error::CommandError::Locked)?;
    destinations::rename(db.conn(), id, &new_name)?;
    Ok(())
}

#[tauri::command]
pub fn rename_destination(state: State<AppState>, id: String, new_name: String) -> CommandResult<()> {
    rename_destination_impl(state.inner(), id, new_name)
}

fn reparent_destination_impl(state: &AppState, id: String, new_parent_id: Option<String>) -> CommandResult<()> {
    let id = parse_uuid(&id)?;
    let new_parent_id = new_parent_id.map(|p| parse_uuid(&p)).transpose()?;
    let guard = state.db.lock().unwrap();
    let db = guard.as_ref().ok_or(crate::error::CommandError::Locked)?;
    destinations::reparent(db.conn(), id, new_parent_id)?;
    Ok(())
}

#[tauri::command]
pub fn reparent_destination(
    state: State<AppState>,
    id: String,
    new_parent_id: Option<String>,
) -> CommandResult<()> {
    reparent_destination_impl(state.inner(), id, new_parent_id)
}

/// Flips a destination's `isSensitive` flag and reconciles the index with it —
/// `MODULE_02_SCHEMA.md` §4, `MODULE_06_UI_SHELL.md` §D2's per-row toggle.
///
/// The flag is written **first**, so retrieval starts refusing the content
/// immediately (#36) even though the purge that follows takes a moment. Then:
///
/// - **Turning it on** purges every one of its items from both stores. §3 says
///   sensitive content is invisible to the pipeline, and anything indexed
///   before the flip would otherwise sit there — reachable only through a
///   per-candidate eligibility check rather than being genuinely absent.
/// - **Turning it off** re-queues the items. They are indexable again, and
///   leaving them out would make previously-findable content silently
///   unfindable, which `MODULE_04` §6 rules out. The catch-up pass would
///   eventually collect them on the next unlock; queuing now just makes it
///   immediate.
///
/// Async because the purge touches LanceDB, so it follows the same discipline
/// as every other async command here: the database guard is taken and dropped
/// around each synchronous step and never held across an `.await` (#59).
///
/// It does **not** gate on the fresh-auth check §4 requires for *viewing*
/// sensitive content. There is no auth layer yet, and the policy belongs to
/// `blurt-app`'s caller per the crate's scope boundary (#10).
async fn set_destination_sensitive_impl(
    state: &AppState,
    paths: &crate::state::RagPaths,
    id: String,
    is_sensitive: bool,
) -> CommandResult<()> {
    let id = parse_uuid(&id)?;

    // Flag first, then collect the items to reconcile — both under one guard,
    // which is dropped before the vector store is touched.
    let item_ids: Vec<uuid::Uuid> = {
        let guard = state.db.lock().unwrap();
        let db = guard.as_ref().ok_or(crate::error::CommandError::Locked)?;
        destinations::set_sensitive(db.conn(), id, is_sensitive)?;
        blurt_schema::repository::items::list_for_destination(db.conn(), id)?
            .into_iter()
            .map(|item| item.id)
            .collect()
    };

    if !is_sensitive {
        // Indexable again. The worker re-reads eligibility per job anyway, so
        // a destination flipped back before these run is handled there.
        if let Some(indexer) = state.indexer() {
            for item_id in item_ids {
                indexer.index_now(crate::indexer::IndexJob { item_id, edit_id: None });
            }
        }
        return Ok(());
    }

    if item_ids.is_empty() {
        return Ok(());
    }

    // Rows first, then vectors — interrupted between the two, what is left is
    // unreachable rather than dangling (`blurt_rag::indexing` write order).
    {
        let guard = state.db.lock().unwrap();
        let db = guard.as_ref().ok_or(crate::error::CommandError::Locked)?;
        for item_id in &item_ids {
            blurt_rag::indexing::forget_rows(db.conn(), *item_id)
                .map_err(|e| crate::error::CommandError::Io(e.to_string()))?;
        }
    }

    let resources = crate::commands::search::rag_resources(state, paths).await?;
    for item_id in item_ids {
        blurt_rag::indexing::forget_vectors(&resources.store, item_id)
            .await
            .map_err(|e| crate::error::CommandError::Io(e.to_string()))?;
    }

    Ok(())
}

fn tombstone_destination_impl(state: &AppState, id: String) -> CommandResult<()> {
    let id = parse_uuid(&id)?;
    let guard = state.db.lock().unwrap();
    let db = guard.as_ref().ok_or(crate::error::CommandError::Locked)?;
    destinations::tombstone(db.conn(), id)?;
    Ok(())
}

#[tauri::command]
pub async fn set_destination_sensitive(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    id: String,
    is_sensitive: bool,
) -> CommandResult<()> {
    let paths = crate::commands::vault::rag_paths(&app)?;
    set_destination_sensitive_impl(state.inner(), &paths, id, is_sensitive).await
}

#[tauri::command]
pub fn tombstone_destination(state: State<AppState>, id: String) -> CommandResult<()> {
    tombstone_destination_impl(state.inner(), id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use blurt_schema::{migrations, Database, MasterKey};

    use crate::error::CommandError;

    fn unlocked_state() -> AppState {
        let db = Database::open_in_memory(&MasterKey::generate()).unwrap();
        migrations::run(db.conn()).unwrap();
        AppState { db: Mutex::new(Some(db)), ..Default::default() }
    }

    #[test]
    fn creates_a_destination() {
        let state = unlocked_state();

        let dto = create_destination_impl(
            &state,
            "Shopping".to_string(),
            "shop".to_string(),
            DestinationKindDto::List,
            None,
            false,
        )
        .unwrap();

        assert_eq!(dto.name, "Shopping");
        assert_eq!(dto.trigger, "shop");
        assert_eq!(dto.kind, DestinationKindDto::List);
        assert!(!dto.is_system, "is_system must never be frontend-settable");
    }

    #[test]
    fn create_destination_fails_when_locked() {
        let state = AppState::default();

        let err = create_destination_impl(
            &state,
            "Shopping".to_string(),
            "shop".to_string(),
            DestinationKindDto::List,
            None,
            false,
        )
        .unwrap_err();

        assert_eq!(err, CommandError::Locked);
    }

    #[test]
    fn get_destination_path_resolves_a_multi_level_chain() {
        let state = unlocked_state();
        let top = {
            let guard = state.db.lock().unwrap();
            destinations::create(
                guard.as_ref().unwrap().conn(),
                "Shopping",
                "shop",
                blurt_schema::repository::DestinationKind::List,
                None,
                false,
                false,
                0,
            )
            .unwrap()
        };

        let path = get_destination_path_impl(&state, top.id.to_string()).unwrap();
        assert_eq!(path.len(), 1);
        assert_eq!(path[0].name, "Shopping");
    }

    #[test]
    fn get_destination_path_rejects_a_malformed_id() {
        let state = unlocked_state();
        let err = get_destination_path_impl(&state, "not-a-uuid".to_string()).unwrap_err();
        assert_eq!(err, CommandError::InvalidId("not-a-uuid".to_string()));
    }

    #[test]
    fn renames_a_destination() {
        let state = unlocked_state();
        let created = create_destination_impl(
            &state,
            "Shopping".to_string(),
            "shop".to_string(),
            DestinationKindDto::List,
            None,
            false,
        )
        .unwrap();

        rename_destination_impl(&state, created.id.clone(), "Groceries".to_string()).unwrap();

        let path = get_destination_path_impl(&state, created.id).unwrap();
        assert_eq!(path[0].name, "Groceries");
    }

    #[test]
    fn reparents_a_destination() {
        let state = unlocked_state();
        let parent = create_destination_impl(
            &state,
            "Errands".to_string(),
            "errands".to_string(),
            DestinationKindDto::List,
            None,
            false,
        )
        .unwrap();
        let child = create_destination_impl(
            &state,
            "Shopping".to_string(),
            "shop".to_string(),
            DestinationKindDto::List,
            None,
            false,
        )
        .unwrap();

        reparent_destination_impl(&state, child.id.clone(), Some(parent.id.clone())).unwrap();

        let path = get_destination_path_impl(&state, child.id).unwrap();
        assert_eq!(path.len(), 2);
        assert_eq!(path[0].name, "Errands");
        assert_eq!(path[1].name, "Shopping");
    }

    #[test]
    fn tombstones_a_destination() {
        let state = unlocked_state();
        let created = create_destination_impl(
            &state,
            "Shopping".to_string(),
            "shop".to_string(),
            DestinationKindDto::List,
            None,
            false,
        )
        .unwrap();

        tombstone_destination_impl(&state, created.id.clone()).unwrap();

        // path() returns an empty chain for a tombstoned/unknown id, per
        // blurt-schema's own get_by_id-returns-None-not-an-error convention.
        let path = get_destination_path_impl(&state, created.id).unwrap();
        assert!(path.is_empty());
    }

    // --- set_destination_sensitive -----------------------------------------

    use crate::indexer::{IndexJob, IndexerHandle, Request};
    use crate::state::RagPaths;
    use blurt_schema::repository::items;

    fn rag_paths(dir: &tempfile::TempDir) -> RagPaths {
        RagPaths {
            vectors: dir.path().join("vectors"),
            embedding_cache: dir.path().join("embedding"),
            gguf: dir.path().join("model.gguf"),
        }
    }

    /// A destination holding one item, plus a recording indexer.
    fn with_one_item(sensitive: bool) -> (AppState, uuid::Uuid, uuid::Uuid, tokio::sync::mpsc::UnboundedReceiver<Request>) {
        let state = unlocked_state();
        let (dest, item) = {
            let guard = state.db.lock().unwrap();
            let conn = guard.as_ref().unwrap().conn();
            let dest = destinations::create(
                conn, "Passwords", "pw", destinations::DestinationKind::List, None, false, sensitive, 0,
            )
            .unwrap();
            let item = items::capture(conn, dest.id, "gmail: hunter2").unwrap();
            (dest.id, item.id)
        };
        let (handle, requests) = IndexerHandle::recording();
        state.indexer.set(handle).unwrap();
        (state, dest, item, requests)
    }

    #[tokio::test]
    async fn marking_a_destination_sensitive_sets_the_flag() {
        let dir = tempfile::tempdir().unwrap();
        let (state, dest, _item, _rx) = with_one_item(false);

        set_destination_sensitive_impl(&state, &rag_paths(&dir), dest.to_string(), true)
            .await
            .unwrap();

        let guard = state.db.lock().unwrap();
        let after = destinations::get_by_id(guard.as_ref().unwrap().conn(), dest).unwrap().unwrap();
        assert!(after.is_sensitive);
    }

    /// The §3 purge: what was already indexed before the flip has to go.
    #[tokio::test]
    async fn marking_a_destination_sensitive_purges_its_items_from_the_index() {
        use blurt_schema::repository::{embeddings, keywords};
        let dir = tempfile::tempdir().unwrap();
        let (state, dest, item, _rx) = with_one_item(false);

        {
            let guard = state.db.lock().unwrap();
            let conn = guard.as_ref().unwrap().conn();
            embeddings::insert_many(
                conn,
                &[blurt_schema::repository::Embedding {
                    id: uuid::Uuid::new_v4(),
                    item_id: item,
                    edit_id: None,
                    vector_ref: uuid::Uuid::new_v4().to_string(),
                    chunk_index: 0,
                    chunk_start_offset: 0,
                    chunk_end_offset: 5,
                }],
            )
            .unwrap();
            keywords::replace_for_item(conn, item, &["gmail".to_string()]).unwrap();
        }

        set_destination_sensitive_impl(&state, &rag_paths(&dir), dest.to_string(), true)
            .await
            .unwrap();

        let guard = state.db.lock().unwrap();
        let conn = guard.as_ref().unwrap().conn();
        assert!(embeddings::list_for_item(conn, item).unwrap().is_empty(), "chunk rows survived the flip");
        assert!(keywords::list_for_item(conn, item).unwrap().is_empty(), "tags survived the flip");
    }

    /// Un-flipping makes the items indexable again, so they are re-queued
    /// rather than left silently unfindable until the next unlock.
    #[tokio::test]
    async fn un_marking_a_destination_queues_its_items_for_reindexing() {
        let dir = tempfile::tempdir().unwrap();
        let (state, dest, item, mut requests) = with_one_item(true);

        set_destination_sensitive_impl(&state, &rag_paths(&dir), dest.to_string(), false)
            .await
            .unwrap();

        assert_eq!(
            requests.try_recv().unwrap(),
            Request::Now(IndexJob { item_id: item, edit_id: None })
        );
    }

    #[tokio::test]
    async fn marking_sensitive_never_queues_indexing() {
        let dir = tempfile::tempdir().unwrap();
        let (state, dest, _item, mut requests) = with_one_item(false);

        set_destination_sensitive_impl(&state, &rag_paths(&dir), dest.to_string(), true)
            .await
            .unwrap();

        assert!(requests.try_recv().is_err(), "a sensitive item must never be queued");
    }

    #[tokio::test]
    async fn a_locked_vault_refuses_the_toggle() {
        let dir = tempfile::tempdir().unwrap();
        let state = AppState::default();

        let err = set_destination_sensitive_impl(
            &state, &rag_paths(&dir), uuid::Uuid::new_v4().to_string(), true,
        )
        .await
        .unwrap_err();

        assert_eq!(err, CommandError::Locked);
    }

    #[tokio::test]
    async fn a_bad_id_is_rejected_before_anything_runs() {
        let dir = tempfile::tempdir().unwrap();
        let (state, _dest, _item, _rx) = with_one_item(false);

        let err = set_destination_sensitive_impl(&state, &rag_paths(&dir), "nope".into(), true)
            .await
            .unwrap_err();

        assert_eq!(err, CommandError::InvalidId("nope".to_string()));
    }
}
