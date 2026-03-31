//! Filesystem-based project context detection.
//!
//! Python source: learning/project_context.py
//!
//! ProjectContextManager -> class ProjectContextManager
//! detect()              -> ProjectContextManager.detect()
//!
//! No database access - pure filesystem analysis. Scans a directory for
//! project manifest files and extracts project metadata: name, languages,
//! frameworks, build tools.
//!
//! Manifest support (9 types):
//!   package.json, pyproject.toml, Cargo.toml, go.mod, pom.xml,
//!   build.gradle / build.gradle.kts, Gemfile, composer.json, pubspec.yaml

use std::collections::HashSet;
use std::path::Path;

/// Detected project context.
///
/// Python source: _empty_context() returns dict with these keys.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ProjectContext {
    pub project_name: String,
    pub languages: Vec<String>,
    pub frameworks: Vec<String>,
    pub build_tool: String,
}

/// Filesystem-based project context detector.
///
/// Python source: class ProjectContextManager
pub struct ProjectContextManager;

impl ProjectContextManager {
    /// Detect project context from filesystem manifests.
    ///
    /// Tries 9 manifest types in priority order (matching Python's
    /// `_MANIFEST_FILES` list), then falls back to extension-based inference.
    ///
    /// Python source: ProjectContextManager.detect()
    pub fn detect(path: &Path) -> ProjectContext {
        if !path.is_dir() {
            return ProjectContext::default();
        }

        // Try each manifest type in priority order
        if let Some(ctx) = Self::try_package_json(path) {
            return ctx;
        }
        if let Some(ctx) = Self::try_pyproject_toml(path) {
            return ctx;
        }
        if let Some(ctx) = Self::try_cargo_toml(path) {
            return ctx;
        }
        if let Some(ctx) = Self::try_go_mod(path) {
            return ctx;
        }
        if let Some(ctx) = Self::try_pom_xml(path) {
            return ctx;
        }
        if let Some(ctx) = Self::try_build_gradle(path) {
            return ctx;
        }
        if let Some(ctx) = Self::try_gemfile(path) {
            return ctx;
        }
        if let Some(ctx) = Self::try_composer_json(path) {
            return ctx;
        }
        if let Some(ctx) = Self::try_pubspec_yaml(path) {
            return ctx;
        }

        // Fallback: infer from file extensions
        Self::infer_from_extensions(path)
    }

    // ------------------------------------------------------------------
    // Manifest parsers
    // ------------------------------------------------------------------

    /// Parse package.json for Node.js/TypeScript projects.
    ///
    /// Python source: _parse_package_json()
    fn try_package_json(path: &Path) -> Option<ProjectContext> {
        let file = path.join("package.json");
        let content = std::fs::read_to_string(&file).ok()?;
        let json: serde_json::Value = serde_json::from_str(&content).ok()?;

        let name = json["name"]
            .as_str()
            .unwrap_or("")
            .to_string();

        let name = if name.is_empty() {
            dir_name(path)
        } else {
            name
        };

        // Collect all dependency names
        let deps = collect_deps(&json);

        // Detect language - TypeScript if typescript is in deps
        let mut languages = if deps.contains("typescript") {
            vec!["TypeScript".to_string()]
        } else {
            vec!["JavaScript".to_string()]
        };

        // Also check for tsconfig.json as a TypeScript signal
        if path.join("tsconfig.json").exists() && !languages.contains(&"TypeScript".to_string()) {
            languages.push("TypeScript".to_string());
        }

        // Detect frameworks from dependencies
        let frameworks = detect_frameworks(&deps);

        Some(ProjectContext {
            project_name: name,
            languages,
            frameworks,
            build_tool: "npm".to_string(),
        })
    }

    /// Parse pyproject.toml for Python projects.
    ///
    /// Python source: _parse_pyproject_toml()
    fn try_pyproject_toml(path: &Path) -> Option<ProjectContext> {
        let file = path.join("pyproject.toml");
        let content = std::fs::read_to_string(&file).ok()?;

        // Simple name extraction via regex (no full TOML parser needed)
        let name = regex::Regex::new(r#"name\s*=\s*["']([^"']+)["']"#)
            .ok()
            .and_then(|re| re.captures(&content))
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|| dir_name(path));

        // Detect frameworks from content
        let content_lower = content.to_lowercase();
        let framework_hints: &[(&str, &str)] = &[
            ("fastapi", "FastAPI"),
            ("django", "Django"),
            ("flask", "Flask"),
            ("pytest", "pytest"),
            ("sqlalchemy", "SQLAlchemy"),
            ("torch", "PyTorch"),
            ("tensorflow", "TensorFlow"),
            ("transformers", "Hugging Face"),
        ];
        let mut frameworks = Vec::new();
        for (key, fw_name) in framework_hints {
            if content_lower.contains(key) {
                frameworks.push(fw_name.to_string());
            }
        }
        frameworks.sort();
        frameworks.dedup();

        let build_tool = if content.contains("[tool.poetry]") {
            "poetry"
        } else if content.contains("[tool.hatch]") {
            "hatch"
        } else {
            "setuptools"
        };

        Some(ProjectContext {
            project_name: name,
            languages: vec!["Python".to_string()],
            frameworks,
            build_tool: build_tool.to_string(),
        })
    }

    /// Parse Cargo.toml for Rust projects.
    ///
    /// Python source: _parse_cargo_toml()
    fn try_cargo_toml(path: &Path) -> Option<ProjectContext> {
        let file = path.join("Cargo.toml");
        let content = std::fs::read_to_string(&file).ok()?;

        let name = regex::Regex::new(r#"name\s*=\s*"([^"]+)""#)
            .ok()
            .and_then(|re| re.captures(&content))
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|| dir_name(path));

        let mut frameworks = Vec::new();
        let framework_hints: &[(&str, &str)] = &[
            ("actix", "Actix"),
            ("axum", "Axum"),
            ("rocket", "Rocket"),
            ("warp", "Warp"),
            ("tokio", "Tokio"),
            ("bevy", "Bevy"),
            ("tauri", "Tauri"),
            ("leptos", "Leptos"),
            ("yew", "Yew"),
        ];
        let content_lower = content.to_lowercase();
        for (key, fw_name) in framework_hints {
            if content_lower.contains(key) {
                frameworks.push(fw_name.to_string());
            }
        }

        Some(ProjectContext {
            project_name: name,
            languages: vec!["Rust".to_string()],
            frameworks,
            build_tool: "cargo".to_string(),
        })
    }

    /// Parse go.mod for Go projects.
    ///
    /// Python source: _parse_go_mod()
    fn try_go_mod(path: &Path) -> Option<ProjectContext> {
        let file = path.join("go.mod");
        let content = std::fs::read_to_string(&file).ok()?;

        let name = content
            .lines()
            .find(|l| l.starts_with("module"))
            .and_then(|l| l.split_whitespace().nth(1))
            .map(|v| v.rsplit('/').next().unwrap_or(v).to_string())
            .unwrap_or_else(|| dir_name(path));

        Some(ProjectContext {
            project_name: name,
            languages: vec!["Go".to_string()],
            frameworks: vec![],
            build_tool: "go".to_string(),
        })
    }

    /// Parse pom.xml for Maven/Java projects.
    ///
    /// Python source: _parse_pom_xml()
    fn try_pom_xml(path: &Path) -> Option<ProjectContext> {
        let file = path.join("pom.xml");
        let content = std::fs::read_to_string(&file).ok()?;

        let name = regex::Regex::new(r"<artifactId>([^<]+)</artifactId>")
            .ok()
            .and_then(|re| re.captures(&content))
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|| dir_name(path));

        let mut frameworks = Vec::new();
        if content.to_lowercase().contains("spring-boot") {
            frameworks.push("Spring Boot".to_string());
        }

        Some(ProjectContext {
            project_name: name,
            languages: vec!["Java".to_string()],
            frameworks,
            build_tool: "maven".to_string(),
        })
    }

    /// Parse build.gradle or build.gradle.kts for Gradle projects.
    ///
    /// Python source: _parse_gradle()
    fn try_build_gradle(path: &Path) -> Option<ProjectContext> {
        let gradle = path.join("build.gradle");
        let gradle_kts = path.join("build.gradle.kts");

        if !gradle.exists() && !gradle_kts.exists() {
            return None;
        }

        Some(ProjectContext {
            project_name: dir_name(path),
            languages: vec!["Java".to_string(), "Kotlin".to_string()],
            frameworks: vec![],
            build_tool: "gradle".to_string(),
        })
    }

    /// Parse Gemfile for Ruby projects.
    ///
    /// Python source: _parse_gemfile()
    fn try_gemfile(path: &Path) -> Option<ProjectContext> {
        let file = path.join("Gemfile");
        let content = std::fs::read_to_string(&file).ok()?;

        let mut frameworks = Vec::new();
        if content.to_lowercase().contains("rails") {
            frameworks.push("Rails".to_string());
        }

        Some(ProjectContext {
            project_name: dir_name(path),
            languages: vec!["Ruby".to_string()],
            frameworks,
            build_tool: "bundler".to_string(),
        })
    }

    /// Parse composer.json for PHP projects.
    ///
    /// Python source: _parse_composer_json()
    fn try_composer_json(path: &Path) -> Option<ProjectContext> {
        let file = path.join("composer.json");
        let content = std::fs::read_to_string(&file).ok()?;
        let json: serde_json::Value = serde_json::from_str(&content).ok()?;

        let name = json["name"]
            .as_str()
            .unwrap_or("")
            .rsplit('/')
            .next()
            .unwrap_or("")
            .to_string();

        let name = if name.is_empty() {
            dir_name(path)
        } else {
            name
        };

        Some(ProjectContext {
            project_name: name,
            languages: vec!["PHP".to_string()],
            frameworks: vec![],
            build_tool: "composer".to_string(),
        })
    }

    /// Parse pubspec.yaml for Dart/Flutter projects.
    ///
    /// Python source: _parse_pubspec_yaml()
    fn try_pubspec_yaml(path: &Path) -> Option<ProjectContext> {
        let file = path.join("pubspec.yaml");
        let content = std::fs::read_to_string(&file).ok()?;

        let name = regex::Regex::new(r"(?m)^name:\s*(\S+)")
            .ok()
            .and_then(|re| re.captures(&content))
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
            .unwrap_or_else(|| dir_name(path));

        let mut frameworks = Vec::new();
        if content.to_lowercase().contains("flutter") {
            frameworks.push("Flutter".to_string());
        }

        Some(ProjectContext {
            project_name: name,
            languages: vec!["Dart".to_string()],
            frameworks,
            build_tool: "pub".to_string(),
        })
    }

    // ------------------------------------------------------------------
    // Extension fallback
    // ------------------------------------------------------------------

    /// Scan directory for source files and infer languages from extensions.
    ///
    /// Python source: ProjectContextManager._infer_from_extensions()
    fn infer_from_extensions(path: &Path) -> ProjectContext {
        /// SYNC: must match Python project_context.py ext_map
        const EXT_TO_LANG: &[(&str, &str)] = &[
            ("py", "Python"),
            ("js", "JavaScript"),
            ("ts", "TypeScript"),
            ("tsx", "TypeScript"),
            ("jsx", "JavaScript"),
            ("rs", "Rust"),
            ("go", "Go"),
            ("java", "Java"),
            ("kt", "Kotlin"),
            ("rb", "Ruby"),
            ("php", "PHP"),
            ("dart", "Dart"),
            ("swift", "Swift"),
            ("cs", "C#"),
            ("cpp", "C++"),
            ("c", "C"),
        ];

        let mut detected: HashSet<String> = HashSet::new();
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                if let Some(ext) = entry.path().extension() {
                    let ext_str = ext.to_string_lossy();
                    for (e, lang) in EXT_TO_LANG {
                        if ext_str == *e {
                            detected.insert(lang.to_string());
                            break;
                        }
                    }
                }
            }
        }

        let mut languages: Vec<String> = detected.into_iter().collect();
        languages.sort();

        ProjectContext {
            project_name: dir_name(path),
            languages,
            frameworks: vec![],
            build_tool: String::new(),
        }
    }
}

// ----------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------

/// Extract the final directory name from a path.
fn dir_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default()
}

/// Collect dependency names from package.json dependencies + devDependencies.
///
/// Python source: inline in _parse_package_json()
fn collect_deps(json: &serde_json::Value) -> HashSet<String> {
    let mut deps = HashSet::new();
    for section in &["dependencies", "devDependencies"] {
        if let Some(obj) = json[*section].as_object() {
            for key in obj.keys() {
                deps.insert(key.clone());
            }
        }
    }
    deps
}

/// Detect frameworks from a set of dependency names.
///
/// Python source: _FRAMEWORK_HINTS dict, used in _parse_package_json()
///
/// SYNC: must match Python project_context.py _FRAMEWORK_HINTS
fn detect_frameworks(deps: &HashSet<String>) -> Vec<String> {
    const FRAMEWORK_HINTS: &[(&str, &str)] = &[
        ("react", "React"),
        ("react-dom", "React"),
        ("vue", "Vue"),
        ("next", "Next.js"),
        ("nuxt", "Nuxt"),
        ("angular", "Angular"),
        ("svelte", "Svelte"),
        ("@sveltejs/kit", "SvelteKit"),
        ("express", "Express"),
        ("fastify", "Fastify"),
        ("nestjs", "NestJS"),
        ("@nestjs/core", "NestJS"),
        ("tailwindcss", "Tailwind CSS"),
        ("jest", "Jest"),
        ("vitest", "Vitest"),
    ];

    let mut frameworks = Vec::new();
    for (dep, fw_name) in FRAMEWORK_HINTS {
        if deps.contains(*dep) {
            frameworks.push(fw_name.to_string());
        }
    }
    frameworks.sort();
    frameworks.dedup();
    frameworks
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// Create a unique temporary directory for test isolation.
    fn test_dir(suffix: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "slmrs_project_context_test_{}_{}",
            suffix,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_detect_cargo_project() {
        let dir = test_dir("cargo");
        fs::write(
            dir.join("Cargo.toml"),
            r#"[package]
name = "my-rust-app"
version = "0.1.0"
edition = "2021"

[dependencies]
axum = "0.7"
tokio = { version = "1", features = ["full"] }
"#,
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "my-rust-app");
        assert_eq!(ctx.languages, vec!["Rust"]);
        assert!(ctx.frameworks.contains(&"Axum".to_string()));
        assert!(ctx.frameworks.contains(&"Tokio".to_string()));
        assert_eq!(ctx.build_tool, "cargo");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_detect_node_project() {
        let dir = test_dir("node");
        fs::write(
            dir.join("package.json"),
            r#"{
  "name": "my-web-app",
  "dependencies": {
    "express": "^4.18.0"
  }
}"#,
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "my-web-app");
        assert_eq!(ctx.languages, vec!["JavaScript"]);
        assert!(ctx.frameworks.contains(&"Express".to_string()));
        assert_eq!(ctx.build_tool, "npm");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_detect_python_project() {
        let dir = test_dir("python");
        fs::write(
            dir.join("pyproject.toml"),
            r#"[project]
name = "my-api"
version = "1.0.0"

[project.dependencies]
fastapi = ">=0.100"

[tool.poetry]
description = "A test project"
"#,
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "my-api");
        assert_eq!(ctx.languages, vec!["Python"]);
        assert!(ctx.frameworks.contains(&"FastAPI".to_string()));
        assert_eq!(ctx.build_tool, "poetry");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_detect_go_project() {
        let dir = test_dir("go");
        fs::write(
            dir.join("go.mod"),
            "module github.com/user/my-go-service\n\ngo 1.21\n",
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "my-go-service");
        assert_eq!(ctx.languages, vec!["Go"]);
        assert_eq!(ctx.build_tool, "go");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_extension_fallback() {
        let dir = test_dir("ext_fallback");
        fs::write(dir.join("main.rs"), "fn main() {}").unwrap();
        fs::write(dir.join("lib.rs"), "pub fn hello() {}").unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert!(ctx.languages.contains(&"Rust".to_string()));
        assert!(ctx.frameworks.is_empty());
        assert!(ctx.build_tool.is_empty());

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_framework_detection() {
        let dir = test_dir("framework");
        fs::write(
            dir.join("package.json"),
            r#"{
  "name": "react-app",
  "dependencies": {
    "react": "^18.0.0",
    "react-dom": "^18.0.0",
    "next": "^14.0.0"
  },
  "devDependencies": {
    "typescript": "^5.0.0",
    "vitest": "^1.0.0"
  }
}"#,
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "react-app");
        assert!(ctx.languages.contains(&"TypeScript".to_string()));
        assert!(ctx.frameworks.contains(&"React".to_string()));
        assert!(ctx.frameworks.contains(&"Next.js".to_string()));
        assert!(ctx.frameworks.contains(&"Vitest".to_string()));

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_empty_directory() {
        let dir = test_dir("empty");

        let ctx = ProjectContextManager::detect(&dir);
        assert!(ctx.languages.is_empty());
        assert!(ctx.frameworks.is_empty());
        assert!(ctx.build_tool.is_empty());
        // project_name falls back to directory name
        assert!(!ctx.project_name.is_empty());

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_nonexistent_path() {
        let path = std::env::temp_dir().join("slmrs_no_such_dir_99999");
        let ctx = ProjectContextManager::detect(&path);
        assert!(ctx.project_name.is_empty());
        assert!(ctx.languages.is_empty());
    }

    #[test]
    fn test_pom_xml_project() {
        let dir = test_dir("maven");
        fs::write(
            dir.join("pom.xml"),
            r#"<?xml version="1.0"?>
<project>
  <artifactId>my-java-app</artifactId>
  <dependencies>
    <dependency>
      <groupId>org.springframework.boot</groupId>
      <artifactId>spring-boot-starter-web</artifactId>
    </dependency>
  </dependencies>
</project>"#,
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "my-java-app");
        assert_eq!(ctx.languages, vec!["Java"]);
        assert!(ctx.frameworks.contains(&"Spring Boot".to_string()));
        assert_eq!(ctx.build_tool, "maven");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_gemfile_project() {
        let dir = test_dir("ruby");
        fs::write(
            dir.join("Gemfile"),
            "source 'https://rubygems.org'\ngem 'rails', '~> 7.0'\n",
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.languages, vec!["Ruby"]);
        assert!(ctx.frameworks.contains(&"Rails".to_string()));
        assert_eq!(ctx.build_tool, "bundler");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_pubspec_yaml_project() {
        let dir = test_dir("dart");
        fs::write(
            dir.join("pubspec.yaml"),
            "name: my_flutter_app\ndependencies:\n  flutter:\n    sdk: flutter\n",
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "my_flutter_app");
        assert_eq!(ctx.languages, vec!["Dart"]);
        assert!(ctx.frameworks.contains(&"Flutter".to_string()));
        assert_eq!(ctx.build_tool, "pub");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_gradle_project() {
        let dir = test_dir("gradle");
        fs::write(dir.join("build.gradle"), "apply plugin: 'java'\n").unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert!(ctx.languages.contains(&"Java".to_string()));
        assert!(ctx.languages.contains(&"Kotlin".to_string()));
        assert_eq!(ctx.build_tool, "gradle");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_composer_json_project() {
        let dir = test_dir("php");
        fs::write(
            dir.join("composer.json"),
            r#"{"name": "vendor/my-php-lib", "require": {}}"#,
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "my-php-lib");
        assert_eq!(ctx.languages, vec!["PHP"]);
        assert_eq!(ctx.build_tool, "composer");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_manifest_priority_order() {
        // When multiple manifests exist, package.json wins (first in list)
        let dir = test_dir("priority");
        fs::write(
            dir.join("package.json"),
            r#"{"name": "node-app", "dependencies": {}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("pyproject.toml"),
            "[project]\nname = \"python-app\"\n",
        )
        .unwrap();

        let ctx = ProjectContextManager::detect(&dir);
        assert_eq!(ctx.project_name, "node-app");
        assert_eq!(ctx.languages, vec!["JavaScript"]);

        fs::remove_dir_all(&dir).ok();
    }
}
