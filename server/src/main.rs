//! Serves the precomputed sweep results in data/ as a read-only API.
//!
//!     GET /api/health
//!     GET /api/sweeps.json                    every sweep, with its summary rows
//!     GET /api/sweeps/<key>/T<T>.json         final geometry for one T
//!     GET /api/sweeps/<key>/T<T>_frames.json  training snapshots for one T

use axum::http::{header::CACHE_CONTROL, HeaderValue, Method};
use axum::{routing::get, Router};
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;
use tower_http::set_header::SetResponseHeaderLayer;

fn app(data_dir: &str) -> Router {
    // The results are public and read-only, so any site may fetch them.
    let cors = CorsLayer::new().allow_origin(Any).allow_methods([Method::GET]);
    // The deploy build puts a .gz next to each file, so nothing is compressed per request.
    let files = Router::new()
        .fallback_service(ServeDir::new(data_dir).precompressed_gzip())
        .layer(SetResponseHeaderLayer::overriding(CACHE_CONTROL, |res: &axum::response::Response| {
            res.status().is_success().then_some(HeaderValue::from_static("public, max-age=300"))
        }));
    Router::new().route("/api/health", get(|| async { "ok" })).nest("/api", files).layer(cors)
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let port = std::env::var("PORT").unwrap_or_else(|_| "8000".into());
    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await.expect("bind port");
    println!("listening on port {port}");
    axum::serve(listener, app("data")).await.expect("serve");
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    async fn fetch(path: &str) -> axum::response::Response {
        app("data").oneshot(Request::get(path).body(Body::empty()).unwrap()).await.unwrap()
    }

    #[tokio::test]
    async fn serves_results() {
        assert_eq!(fetch("/api/health").await.status(), 200);
        let res = fetch("/api/sweeps.json").await;
        assert_eq!(res.status(), 200);
        assert_eq!(res.headers()["content-type"], "application/json");
        assert_eq!(res.headers()["access-control-allow-origin"], "*");
    }

    #[tokio::test]
    async fn serves_nothing_else() {
        for path in ["/", "/api/nope.json", "/api/../Cargo.toml", "/api/%2e%2e/Cargo.toml", "/api/..%2fCargo.toml"] {
            let res = fetch(path).await;
            assert_eq!(res.status(), 404, "{path}");
            assert!(!res.headers().contains_key("cache-control"), "{path}");
        }
    }
}
