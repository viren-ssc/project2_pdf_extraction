"""Focused tests for canonical form normalization and semantic text."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SCRIPT_FOLDER = Path(__file__).resolve().parent

if str(SCRIPT_FOLDER) not in sys.path:
    sys.path.insert(0, str(SCRIPT_FOLDER))

from canonical_document import (  # noqa: E402
    build_canonical_forms,
    normalize_form_field_type,
)


def native_form(
    fields: dict[str, dict[str, object]],
) -> dict[str, object]:
    return {
        "page_number": 4,
        "method": "pymupdf_native_widgets",
        "status": "success",
        "field_completeness": "complete",
        "output_language": "en",
        "fields": fields,
    }


class CanonicalFormSerializationTests(unittest.TestCase):
    def canonical_native(
        self,
        fields: dict[str, dict[str, object]],
        widgets: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        return build_canonical_forms(
            [native_form(fields)], widgets or []
        )[0]

    def test_native_text_field_and_blank_field(self) -> None:
        form = self.canonical_native({
            "first_name": {
                "field_name": "first_name",
                "field_label": "First Name",
                "field_type": "Text",
                "value": "John",
            },
            "middle_name": {
                "field_name": "middle_name",
                "field_label": "Middle Name",
                "field_type": "Text",
                "value": "",
            },
        })

        self.assertEqual(form["fields"][0]["field_type"], "text")
        self.assertEqual(form["training_text"], "Form\n\nFirst Name: John")
        self.assertNotIn("Middle Name", form["training_text"])

    def test_boolean_checkbox_uses_a_semantic_value(self) -> None:
        form = self.canonical_native({
            "consent": {
                "field_name": "consent",
                "field_label": "Consent",
                "field_type": "CheckBox",
                "value": True,
                "raw_value": "Yes",
                "field_flags": 2,
                "bbox": [1, 2, 3, 4],
                "button_states": {"normal": ["Off", "Yes"]},
            },
        })

        field = form["fields"][0]
        self.assertEqual(form["training_text"], "Form\n\nConsent: Yes")
        self.assertEqual(
            field["bounding_box"],
            {"left": 1.0, "top": 2.0, "right": 3.0, "bottom": 4.0},
        )
        self.assertEqual(field["button_states"]["normal"], ["Off", "Yes"])

    def test_checkbox_group_lists_each_known_option(self) -> None:
        widgets = [{
            "page_number": 4,
            "field_name": "contact_method",
            "field_label": "Contact Method",
            "field_type": "CheckBox",
            "semantic_value": True,
            "raw_value": "Email",
            "button_states": {"normal": ["Off", "Email"]},
        }, {
            "page_number": 4,
            "field_name": "contact_method",
            "field_label": "Contact Method",
            "field_type": "CheckBox",
            "semantic_value": False,
            "raw_value": "Off",
            "button_states": {"normal": ["Off", "Phone"]},
        }]

        form = self.canonical_native({}, widgets)

        self.assertEqual(form["fields"][0]["field_type"], "checkbox_group")
        self.assertEqual(form["fields"][0]["value"], ["Email"])
        self.assertEqual(
            form["fields"][0]["options"][1]["button_states"]["normal"],
            ["Off", "Phone"],
        )
        self.assertEqual(
            form["training_text"],
            "Form\n\nContact Method:\n"
            "- Email: selected\n"
            "- Phone: not selected",
        )

    def test_radio_group_emits_only_the_selected_semantic_choice(self) -> None:
        widgets = [{
            "page_number": 4,
            "field_name": "employment_status",
            "field_label": "Employment Status",
            "field_type": "RadioButton",
            "semantic_value": False,
            "raw_value": "Off",
            "button_states": {"normal": ["Off", "Full-time"]},
        }, {
            "page_number": 4,
            "field_name": "employment_status",
            "field_label": "Employment Status",
            "field_type": "RadioButton",
            "semantic_value": True,
            "raw_value": "Part-time",
            "button_states": {"normal": ["Off", "Part-time"]},
        }]

        form = self.canonical_native({}, widgets)

        self.assertEqual(form["fields"][0]["field_type"], "radio")
        self.assertEqual(form["fields"][0]["value"], "Part-time")
        self.assertEqual(
            form["training_text"],
            "Form\n\nEmployment Status: Part-time",
        )
        self.assertNotIn("Full-time:", form["training_text"])

    def test_unnamed_same_name_options_remain_separate(self) -> None:
        widgets = [{
            "page_number": 4,
            "field_name": "choice",
            "field_label": "Choice",
            "field_type": "RadioButton",
            "semantic_value": False,
            "raw_value": "Off",
            "button_states": {"normal": ["Off"]},
        }, {
            "page_number": 4,
            "field_name": "choice",
            "field_label": "Choice",
            "field_type": "RadioButton",
            "semantic_value": True,
            "raw_value": "Yes",
            "button_states": {"normal": ["Off"]},
        }]

        form = self.canonical_native({}, widgets)

        self.assertEqual(len(form["fields"]), 2)
        self.assertEqual(
            [field["field_id"] for field in form["fields"]],
            ["field_0001", "field_0002"],
        )
        self.assertEqual(
            [field["field_type"] for field in form["fields"]],
            ["radio", "radio"],
        )

    def test_field_type_normalization(self) -> None:
        expected = {
            "Text": "text",
            "CheckBox": "checkbox",
            "Radio Button": "radio",
            "ComboBox": "choice",
            "PushButton": "button",
            "Signature": "signature",
            "source-private-type": "unknown",
        }
        self.assertEqual(
            {value: normalize_form_field_type(value) for value in expected},
            expected,
        )

    def test_unicode_and_special_characters_remain_plain_text(self) -> None:
        form = self.canonical_native({
            "first_name": {
                "field_label": "Prénom",
                "field_type": "Text",
                "value": "François & <ami> | \"Québec\" 'Canada'",
            },
            "province": {
                "field_label": "Province",
                "field_type": "Choice",
                "value": "Québec",
            },
        })

        self.assertIn("Prénom: François & <ami> | \"Québec\" 'Canada'", form["training_text"])
        self.assertIn("Province: Québec", form["training_text"])
        self.assertNotIn("&lt;", form["training_text"])
        self.assertNotIn("&amp;", form["training_text"])

    def test_uncertain_flattened_form_does_not_promote_fields(self) -> None:
        readable = "Employee Information\nFirst Name\nJohn\nFull Time\nX"
        legacy_form = {
            "page_number": 7,
            "method": "docling_generic_form_parser",
            "status": "success",
            "field_completeness": "unknown",
            "readable_text": readable,
            "fields": {
                "field_001": {
                    "field_label": "First Name",
                    "value": "John",
                },
            },
            "metrics": {"candidate_count": 1},
        }

        form = build_canonical_forms([legacy_form], [])[0]

        self.assertEqual(form["fields"], [])
        self.assertFalse(form["uncertainty"]["structure_reliable"])
        self.assertIn(
            "field_value_relationships_unverified",
            form["uncertainty"]["reasons"],
        )
        self.assertEqual(form["raw_text"], readable)
        self.assertEqual(form["training_text"], f"Form content:\n\n{readable}")
        self.assertNotIn("First Name: John", form["training_text"])


if __name__ == "__main__":
    unittest.main()
