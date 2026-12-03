import AudioCommon
import Foundation

/// SentencePiece-based vocabulary for Parakeet TDT.
///
/// Loads a `vocab.json` mapping from token ID strings to token strings,
/// and decodes sequences using SentencePiece conventions (`▁` → space).
public struct ParakeetVocabulary: Sendable {
    /// Mapping from token ID to token string.
    private let idToToken: [Int: String]

    /// Token IDs used for model control rather than transcript text.
    ///
    /// Parakeet's tokenizer interleaves plain digit tokens with control tokens, so token IDs
    /// cannot be classified using a numeric boundary. Special tokens use angle-bracket syntax
    /// (`<unk>`, `<pad>`, `<|pnc|>`, `<|en|>`, and similar).
    private let specialTokenIds: Set<Int>

    /// Number of tokens in the vocabulary (excluding blank).
    public var count: Int { idToToken.count }

    /// Initialize from a pre-loaded dictionary.
    public init(idToToken: [Int: String]) {
        self.idToToken = idToToken
        self.specialTokenIds = Self.extractSpecialTokenIds(from: idToToken)
    }

    /// Whether an emitted token belongs in transcript text.
    ///
    /// Unknown IDs are excluded as well: a model/vocabulary mismatch should not contribute an
    /// undecodable token or confidence score to the returned transcription.
    func isTextToken(_ id: Int) -> Bool {
        idToToken[id] != nil && !specialTokenIds.contains(id)
    }

    private static func extractSpecialTokenIds(from idToToken: [Int: String]) -> Set<Int> {
        Set(idToToken.compactMap { id, token in
            token.hasPrefix("<") && token.hasSuffix(">") ? id : nil
        })
    }

    /// Load vocabulary from a `vocab.json` file.
    ///
    /// Expected format: `{"0": "▁the", "1": "▁a", ...}`
    public static func load(from url: URL) throws -> ParakeetVocabulary {
        let data = try Data(contentsOf: url)
        let raw = try JSONDecoder().decode([String: String].self, from: data)

        var mapping = [Int: String]()
        mapping.reserveCapacity(raw.count)
        for (key, value) in raw {
            guard let id = Int(key) else { continue }
            mapping[id] = value
        }

        return ParakeetVocabulary(idToToken: mapping)
    }

    /// Decode a sequence of token IDs into text.
    ///
    /// Applies SentencePiece conventions:
    /// - `▁` (U+2581) at the start of a token becomes a space
    /// - Leading space on the final result is trimmed
    public func decode(_ tokenIds: [Int]) -> String {
        var pieces = [String]()
        pieces.reserveCapacity(tokenIds.count)

        for id in tokenIds {
            guard let token = idToToken[id] else { continue }
            // Replace SentencePiece word-boundary marker with space
            let text = token.replacingOccurrences(of: "\u{2581}", with: " ")
            pieces.append(text)
        }

        let joined = pieces.joined()
        // Trim leading space that comes from the first token's ▁ prefix
        return joined.trimmingCharacters(in: .whitespaces)
    }

    /// Decode token IDs into words with per-word confidence scores.
    ///
    /// Groups consecutive tokens into words using SentencePiece `▁` boundaries.
    /// Each word's confidence is exp(mean log-prob of its tokens), clamped to 0–1.
    public func decodeWords(_ tokenIds: [Int], logProbs: [Float]) -> [WordConfidence] {
        guard tokenIds.count == logProbs.count else {
            return [WordConfidence(word: decode(tokenIds), confidence: 0)]
        }

        var words = [WordConfidence]()
        var currentWord = ""
        var currentLogProbs = [Float]()

        for (i, id) in tokenIds.enumerated() {
            guard let token = idToToken[id] else { continue }

            let startsNewWord = token.hasPrefix("\u{2581}")
            let text = token.replacingOccurrences(of: "\u{2581}", with: "")

            if startsNewWord && !currentWord.isEmpty {
                // Flush previous word
                let meanLP = currentLogProbs.reduce(0, +) / Float(currentLogProbs.count)
                words.append(WordConfidence(word: currentWord, confidence: min(1.0, exp(meanLP))))
                currentWord = ""
                currentLogProbs = []
            }

            currentWord += text
            currentLogProbs.append(logProbs[i])
        }

        // Flush last word
        if !currentWord.isEmpty {
            let meanLP = currentLogProbs.reduce(0, +) / Float(currentLogProbs.count)
            words.append(WordConfidence(word: currentWord, confidence: min(1.0, exp(meanLP))))
        }

        return words
    }
}
