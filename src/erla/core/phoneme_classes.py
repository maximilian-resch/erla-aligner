"""
Phoneme classification system for German SAMPA phonemes.
"""

from enum import Enum
from typing import Set


class PhonemeType(Enum):
    """Basic phoneme type classification."""
    VOWEL = "vowel"
    CONSONANT = "consonant"
    UNKNOWN = "unknown"


class VowelLength(Enum):
    """Vowel length classification."""
    SHORT = "short"
    LONG = "long"
    FREE_DIPHTHONG = "free diphthong"
    CENTERED_DIPHTHONG = "centered diphthong"
    UNSTRESSED_VOWEL = "unstressed vowel"
    UNKNOWN = "unknown"


class MannerOfArticulation(Enum):
    """Consonant manner of articulation."""
    PLOSIVE = "plosive"
    FRICATIVE = "fricative"
    NASAL = "nasal"
    TRILL = "trill"
    APPROXIMANT = "approximant"
    LATERAL_APPROXIMANT = "lateral approximant"
    AFFRICATE = "affricate"
    GLOTTAL_STOP = "glottal stop"
    GLOTTALIZATION = "glottalization"
    UNKNOWN = "unknown"


class PhonemeClassifier:
    """
    Classifier for German SAMPA phonemes.

    Based on standard German SAMPA encoding:
    https://www.phonetik.uni-muenchen.de/forschung/Bas/BasSAMPA
    https://www.bas.uni-muenchen.de/forschung/Bas/BasGermanPronunciation/node9.html
    https://www.coli.uni-saarland.de/elaut/Languages_Sites/sampaDeutsch.htm
    """

    # Vowels
    SHORT_VOWELS: Set[str] = {"I", "Y", "U", "E", "O", "9", "a"}  # also called "checked vowels"
    LONG_VOWELS: Set[str] = {"i:", "y:", "u:", "e:", "2:", "o:", "E:", "a:"}  # also called "free vowels"
    FREE_DIPHTHONGS: Set[str] = {"aI", "aU", "OY"}
    UNSTRESSED_VOWELS: Set[str] = {"@", "6"}
    CENTERED_DIPHTHONGS: Set[str] = {"i:6", "I6", "y:6", "Y6", "e:6", "E6", "E:6", "2:6", "96", "a:6", "a6", "u:6",
                                     "U6", "o:6",
                                     "O6"}  # hard to determine, mostly irrelevant for performance evaluation

    # Consonants
    PLOSIVES: Set[str] = {"p", "b", "t", "d", "k", "g"}
    NASALS: Set[str] = {"m", "n", "N"}
    TRILL: Set[str] = {"r", "R"}
    FRICATIVES: Set[str] = {"f", "v", "s", "z", "S", "Z", "C", "x", "R", "h"}
    APPROXIMANTS: Set[str] = {"j"}  # sound between fricative and vowel
    LATERAL_APPROXIMANTS: Set[str] = {"l"}
    AFFRICATES: Set[str] = {"pf", "ts", "tS",
                            "dZ"}  # dZ occurs mostly in loanwords (e.g. Dschungel), often replaced by tS
    GLOTTAL_STOP: Set[str] = {"Q"}
    GLOTTALIZATION: Set[str] = {"q"}

    def __init__(self):
        """Initialize classifier with phoneme inventories."""
        self._all_vowels = self.SHORT_VOWELS | self.LONG_VOWELS | self.FREE_DIPHTHONGS | self.UNSTRESSED_VOWELS | self.CENTERED_DIPHTHONGS
        self._all_consonants = (
                self.PLOSIVES | self.FRICATIVES | self.NASALS |
                self.TRILL | self.APPROXIMANTS | self.AFFRICATES |
                self.LATERAL_APPROXIMANTS | self.GLOTTAL_STOP | self.GLOTTALIZATION
        )

    def get_type(self, phoneme: str) -> PhonemeType:
        """Determine if phoneme is vowel or consonant."""
        phoneme = self._normalize(phoneme)

        if phoneme in self._all_vowels:
            return PhonemeType.VOWEL
        elif phoneme in self._all_consonants:
            return PhonemeType.CONSONANT
        else:
            return PhonemeType.UNKNOWN

    def get_vowel_length(self, phoneme: str) -> VowelLength:
        """Get vowel length classification."""
        phoneme = self._normalize(phoneme)

        if phoneme in self.SHORT_VOWELS:
            return VowelLength.SHORT
        elif phoneme in self.LONG_VOWELS:
            return VowelLength.LONG
        elif phoneme in self.FREE_DIPHTHONGS:
            return VowelLength.FREE_DIPHTHONG
        elif phoneme in self.CENTERED_DIPHTHONGS:
            return VowelLength.CENTERED_DIPHTHONG
        elif phoneme in self.UNSTRESSED_VOWELS:
            return VowelLength.UNSTRESSED_VOWEL
        else:
            return VowelLength.UNKNOWN

    def get_manner(self, phoneme: str) -> MannerOfArticulation:
        """Get consonant manner of articulation."""
        phoneme = self._normalize(phoneme)

        if phoneme in self.PLOSIVES:
            return MannerOfArticulation.PLOSIVE
        elif phoneme in self.FRICATIVES:
            return MannerOfArticulation.FRICATIVE
        elif phoneme in self.NASALS:
            return MannerOfArticulation.NASAL
        elif phoneme in self.TRILL:
            return MannerOfArticulation.TRILL
        elif phoneme in self.APPROXIMANTS:
            return MannerOfArticulation.APPROXIMANT
        elif phoneme in self.AFFRICATES:
            return MannerOfArticulation.AFFRICATE
        elif phoneme in self.LATERAL_APPROXIMANTS:
            return MannerOfArticulation.LATERAL_APPROXIMANT
        elif phoneme in self.GLOTTAL_STOP:
            return MannerOfArticulation.GLOTTAL_STOP
        elif phoneme in self.GLOTTALIZATION:
            return MannerOfArticulation.GLOTTALIZATION
        else:
            return MannerOfArticulation.UNKNOWN

    def is_vowel(self, phoneme: str) -> bool:
        """Check if phoneme is a vowel."""
        return self.get_type(phoneme) == PhonemeType.VOWEL

    def is_consonant(self, phoneme: str) -> bool:
        """Check if phoneme is a consonant."""
        return self.get_type(phoneme) == PhonemeType.CONSONANT

    @staticmethod
    def _normalize(phoneme: str) -> str:
        """Normalize phoneme label."""
        return phoneme.strip()

    def get_description(self, phoneme: str) -> str:
        """Get a human-readable description of the phoneme."""
        phoneme = self._normalize(phoneme)
        ptype = self.get_type(phoneme)

        if ptype == PhonemeType.VOWEL:
            length = self.get_vowel_length(phoneme)
            return f"{length.value} vowel"
        elif ptype == PhonemeType.CONSONANT:
            manner = self.get_manner(phoneme)
            return f"{manner.value}"
        else:
            return "unknown phoneme"
