//! The `sktbl1` file format and its parser.
//!
//! A table file is the magic `SKTBL1` and LF, then UTF-8 rows of at most
//! [`MAX_TABLE_BYTES`] in total. Each row is `prompt<TAB>response<LF>`.
//! Prompts are unique, neither side is empty or holds another tab or a
//! carriage return, and every row ends with LF. Only completely empty lines
//! are skipped. A line holding only spaces, tabs or a carriage return is
//! malformed.

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

/// Bytes every table file starts with.
pub const MAGIC: &[u8] = b"SKTBL1\n";
/// Largest table file the loader reads, in bytes.
pub const MAX_TABLE_BYTES: u64 = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableError {
    Open,
    NotRegularFile,
    Read,
    TooLarge,
    Magic,
    NotUtf8,
    Unterminated,
    MalformedRow { line: usize },
    DuplicatePrompt { line: usize },
    Empty,
}

impl fmt::Display for TableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Open => f.write_str("table file cannot be opened"),
            Self::NotRegularFile => f.write_str("table path is not a regular file"),
            Self::Read => f.write_str("table file cannot be read"),
            Self::TooLarge => write!(f, "table file exceeds {MAX_TABLE_BYTES} bytes"),
            Self::Magic => f.write_str("table file does not start with the sktbl1 magic"),
            Self::NotUtf8 => f.write_str("table rows are not UTF-8"),
            Self::Unterminated => f.write_str("table file ends inside a row"),
            Self::MalformedRow { line } => write!(f, "table line {line} is malformed"),
            Self::DuplicatePrompt { line } => write!(f, "table line {line} repeats a prompt"),
            Self::Empty => f.write_str("table has no rows"),
        }
    }
}

impl std::error::Error for TableError {}

/// The bytes of one table file and their SHA-256 digest.
pub struct TableFile {
    pub bytes: Vec<u8>,
    /// Lowercase hex SHA-256 of `bytes`.
    pub sha256: String,
}

/// Reads one regular file of at most [`MAX_TABLE_BYTES`] and digests all of
/// it. The path is checked before opening so that a FIFO cannot block the
/// open and a directory is refused the same way on every platform. The
/// opened handle is checked again, and the size once more while reading, so
/// a file replaced or grown after the first check is still refused.
pub fn read_file(path: &Path) -> Result<TableFile, TableError> {
    let metadata = std::fs::metadata(path).map_err(|_| TableError::Open)?;
    if !metadata.is_file() {
        return Err(TableError::NotRegularFile);
    }
    let file = File::open(path).map_err(|_| TableError::Open)?;
    let metadata = file.metadata().map_err(|_| TableError::Read)?;
    if !metadata.is_file() {
        return Err(TableError::NotRegularFile);
    }
    if metadata.len() > MAX_TABLE_BYTES {
        return Err(TableError::TooLarge);
    }
    let mut bytes = Vec::new();
    file.take(MAX_TABLE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| TableError::Read)?;
    if bytes.len() as u64 > MAX_TABLE_BYTES {
        return Err(TableError::TooLarge);
    }
    let sha256 = hex::encode(Sha256::digest(&bytes));
    Ok(TableFile { bytes, sha256 })
}

/// A parsed lookup table from prompt to response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    rows: HashMap<String, String>,
}

impl Table {
    /// Parses a whole table file, magic included.
    pub fn parse(bytes: &[u8]) -> Result<Self, TableError> {
        if bytes.len() as u64 > MAX_TABLE_BYTES {
            return Err(TableError::TooLarge);
        }
        let body = bytes.strip_prefix(MAGIC).ok_or(TableError::Magic)?;
        let body = std::str::from_utf8(body).map_err(|_| TableError::NotUtf8)?;
        let body = match body.strip_suffix('\n') {
            Some(rows) => rows,
            None if body.is_empty() => return Err(TableError::Empty),
            None => return Err(TableError::Unterminated),
        };
        let mut rows = HashMap::new();
        // Line 1 is the magic. `split` keeps any CR so that it is refused.
        for (index, row) in body.split('\n').enumerate() {
            let line = index + 2;
            if row.is_empty() {
                continue;
            }
            let (prompt, response) = parse_row(row).ok_or(TableError::MalformedRow { line })?;
            if rows
                .insert(prompt.to_owned(), response.to_owned())
                .is_some()
            {
                return Err(TableError::DuplicatePrompt { line });
            }
        }
        if rows.is_empty() {
            return Err(TableError::Empty);
        }
        Ok(Self { rows })
    }

    /// The response for exactly `prompt`.
    #[must_use]
    pub fn lookup(&self, prompt: &str) -> Option<&str> {
        self.rows.get(prompt).map(String::as_str)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

fn parse_row(row: &str) -> Option<(&str, &str)> {
    if row.contains('\r') {
        return None;
    }
    let (prompt, response) = row.split_once('\t')?;
    let valid = !prompt.is_empty() && !response.is_empty() && !response.contains('\t');
    valid.then_some((prompt, response))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(rows: &str) -> Result<Table, TableError> {
        Table::parse(format!("SKTBL1\n{rows}").as_bytes())
    }

    #[test]
    fn fixture_parses_into_three_rows() {
        let bytes = include_bytes!("../fixtures/english.sktbl");
        let parsed = Table::parse(bytes).unwrap();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed.lookup("hello"), Some("world"));
        assert_eq!(parsed.lookup("bye"), Some("goodbye"));
        assert_eq!(parsed.lookup("test"), Some("small example"));
        assert_eq!(parsed.lookup("Hello"), None);
    }

    #[test]
    fn blank_lines_are_skipped() {
        let parsed = table("\na\tb\n\nc\td\n").unwrap();
        assert_eq!(parsed.len(), 2);
    }

    #[test]
    fn whitespace_only_rows_are_malformed_among_valid_rows() {
        for stray in ["  ", "\t", "\t\t", "\r", " \t\r"] {
            assert_eq!(
                table(&format!("a\tb\n{stray}\nc\td\n")),
                Err(TableError::MalformedRow { line: 3 }),
                "{stray:?}"
            );
        }
    }

    #[test]
    fn data_at_the_size_limit_parses_and_beyond_it_is_refused() {
        let row = b"a\tb\n";
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(row);
        let padding = MAX_TABLE_BYTES as usize - bytes.len();
        bytes.resize(bytes.len() + padding, b'\n');
        assert_eq!(Table::parse(&bytes).map(|t| t.len()), Ok(1));
        bytes.push(b'\n');
        assert_eq!(Table::parse(&bytes), Err(TableError::TooLarge));
    }

    #[test]
    fn malformed_rows_are_refused_after_valid_rows() {
        assert_eq!(
            table("a\tb\nc\n"),
            Err(TableError::MalformedRow { line: 3 })
        );
    }

    #[test]
    fn multibyte_text_is_kept() {
        assert_eq!(
            table("héllo\twörld\n").unwrap().lookup("héllo"),
            Some("wörld")
        );
    }

    #[test]
    fn wrong_magic_is_refused() {
        assert_eq!(Table::parse(b"SKTBL2\na\tb\n"), Err(TableError::Magic));
        assert_eq!(Table::parse(b"SKTBL1"), Err(TableError::Magic));
        assert_eq!(Table::parse(b""), Err(TableError::Magic));
    }

    #[test]
    fn invalid_utf8_is_refused() {
        assert_eq!(Table::parse(b"SKTBL1\na\t\xff\n"), Err(TableError::NotUtf8));
    }

    #[test]
    fn unterminated_row_is_refused() {
        assert_eq!(table("a\tb"), Err(TableError::Unterminated));
    }

    #[test]
    fn malformed_rows_are_refused() {
        for rows in ["ab\n", "\tb\n", "a\t\n", "a\tb\tc\n", "a\tb\r\n"] {
            assert_eq!(
                table(rows),
                Err(TableError::MalformedRow { line: 2 }),
                "{rows:?}"
            );
        }
    }

    #[test]
    fn duplicate_prompt_is_refused() {
        assert_eq!(
            table("a\tb\na\tc\n"),
            Err(TableError::DuplicatePrompt { line: 3 })
        );
    }

    #[test]
    fn empty_table_is_refused() {
        assert_eq!(table(""), Err(TableError::Empty));
        assert_eq!(table("\n\n"), Err(TableError::Empty));
    }

    #[test]
    fn read_file_digests_the_fixture() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/english.sktbl");
        let file = read_file(&path).unwrap();
        assert_eq!(
            file.sha256,
            "438ea11227c50861c49eab247de5f1c95c98f2ab0f34b0faaf3022fd38f31377"
        );
    }

    #[test]
    fn read_file_refuses_directories_and_large_files() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            read_file(dir.path()).err(),
            Some(TableError::NotRegularFile)
        );
        let large = dir.path().join("large.sktbl");
        std::fs::write(&large, vec![b'a'; MAX_TABLE_BYTES as usize + 1]).unwrap();
        assert_eq!(read_file(&large).err(), Some(TableError::TooLarge));
        assert_eq!(
            read_file(&dir.path().join("missing")).err(),
            Some(TableError::Open)
        );
    }
}
