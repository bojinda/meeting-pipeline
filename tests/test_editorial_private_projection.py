"""Private-sensitive notes projection; raw evidence and hard guards stay intact."""
import sys,pathlib,unittest,copy,json,tempfile,contextlib,io
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'bin'))
from meeting_postprocess import editorial as ed
from tests.test_editorial_notes import fixture
P=ROOT
class PrivacyProjectionTests(unittest.TestCase):
 def test_private_paragraph_preserved_and_removed_from_view(self):
  chunks,raw,notes=fixture();before=copy.deepcopy(notes);sensitive={'text':'The participant discussed a medical history.','source_ids':['3:L1']};notes['issues'][0]['paragraphs'].append(sensitive);original=copy.deepcopy(notes);selected,changes=ed.triage_notes(notes,ed.source_records(chunks));self.assertEqual(notes,original);self.assertNotIn(sensitive,selected['issues'][0]['paragraphs']);self.assertEqual(selected['concerns'][-1]['text'],sensitive['text']);self.assertEqual(changes[0]['code'],'notes_confidential_block_withheld');ed.validate_notes(selected,ed.source_records(chunks),'')
 def test_direct_guard_remains_blocking(self):
  with self.assertRaises(ed.EditorialFailure):ed._plain('The medical history was discussed.',identity_review=True)
 def test_all_private_business_still_refuses(self):
  chunks,raw,notes=fixture();notes['issues']=[{'heading':'Private','paragraphs':[{'text':'The medical history was discussed.','source_ids':['3:L1']}]}];selected,_=ed.triage_notes(notes,ed.source_records(chunks))
  with self.assertRaisesRegex(ed.EditorialFailure,'confidential_notes_content'):ed.validate_notes(selected,ed.source_records(chunks),'')
 def test_private_unknown_references_still_block(self):
  chunks,raw,notes=fixture();notes['issues'][0]['paragraphs'].append({'text':'A medical history was discussed.','source_ids':['invented']});selected,_=ed.triage_notes(notes,ed.source_records(chunks))
  with self.assertRaises(ed.EditorialFailure):ed.validate_notes(selected,ed.source_records(chunks),'')
 def test_full_held_generation_has_no_sensitive_notes_prose(self):
  chunks,raw,notes=fixture();notes['issues'][0]['paragraphs'].append({'text':'The medical history was discussed.','source_ids':['3:L1']});calls=[]
  def generate(prompt,**kwargs):calls.append(prompt);return [json.dumps(raw),json.dumps(notes),'# Detailed Minutes\nDiscussion recorded.'][len(calls)-1]
  class Budget:
   measurements=[]
   def measure(self,*a):return {'fits':True,'reserved_output':100}
  with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
   D=pathlib.Path(d);status=ed.run(D,chunks,'summary','current','',[],[],{},[],[],P/'prompts/meeting',generate,False,budget=Budget());self.assertEqual(status,0);self.assertNotIn('medical history',(D/'meeting-notes-draft.md').read_text());self.assertIn('medical history',(D/ed.NOTES_EVIDENCE).read_text());self.assertIn('medical history',(D/ed.RESPONSE).read_text());self.assertEqual(json.loads((D/ed.REVIEW).read_text())['status'],'review_hold')

class NotesFormattingTests(unittest.TestCase):
    def test_comparison_symbols_and_identifiers_survive_validation_and_rendering(self):
        chunks, _, notes = fixture()
        block = notes["issues"][0]["paragraphs"][0]
        block["text"] = "Review #7 for unit A_2 when time is >30 minutes or <5 minutes."
        notes["issues"][0]["heading"] = "Unit #7_A"
        records = ed.source_records(chunks)
        selected, findings = ed.triage_notes(notes, records)
        self.assertEqual(findings, [])
        clean = ed.validate_notes(selected, records, "")
        self.assertEqual(clean["issues"][0]["paragraphs"][0]["text"], block["text"])
        self.assertEqual(clean["issues"][0]["heading"], notes["issues"][0]["heading"])
        document = ed.render_notes(clean, {"items": []})
        self.assertIn(r"## Unit \#7\_A", document)
        self.assertIn(r"Review \#7 for unit A\_2 when time is \>30 minutes or \<5 minutes.", document)

    def test_model_text_cannot_create_markdown_blocks_or_emphasis(self):
        chunks, _, notes = fixture()
        paragraphs = notes["issues"][0]["paragraphs"]
        for text in ("## Important Notes", "> Quoted", "1. Numbered", "---", "~~~", "**Important**"):
            paragraphs.append({"text": text, "source_ids": ["3:L8"]})
        clean = ed.validate_notes(notes, ed.source_records(chunks), "")
        document = ed.render_notes(clean, {"items": []})
        for literal in (r"\#\# Important Notes", r"\> Quoted", r"1\. Numbered", r"\---", r"\~\~\~", r"\*\*Important\*\*"):
            self.assertIn(literal, document.splitlines())

    def test_unsafe_markup_links_and_line_breaks_still_fail_validation(self):
        chunks, _, notes = fixture()
        records = ed.source_records(chunks)
        for text in ("<img/src=x>", "<!-- hidden -->", "[open](javascript:example)",
                     "![image](other)", "Visit HTTPS://example.invalid", "First\rSecond"):
            with self.subTest(text=text):
                notes["issues"][0]["paragraphs"][0]["text"] = text
                with self.assertRaisesRegex(ed.EditorialFailure, "invalid_plain_text"):
                    ed.validate_notes(notes, records, "")


class ExplicitConfidentialityTests(unittest.TestCase):
    def test_cited_account_is_held_even_when_output_omits_the_cue(self):
        chunks, _, notes = fixture()
        chunks[2]["text"] += (
            "\n[Taylor] Just off the record, I heard the role might be eliminated."
            "\n[Taylor] The decision was reportedly delayed."
            "\n[Taylor] I have no confirmation."
            "\n[Taylor] The training calendar was approved."
            "\n[Riley] They took the warning off my record."
            "\n[Riley] This is on the record."
        )
        records = ed.source_records(chunks)
        withheld = {"text": "The role change was reportedly delayed.", "source_ids": ["3:L13"]}
        public = [
            {"text": "The training calendar was approved.", "source_ids": ["3:L15"]},
            {"text": "A participant reported having the warning taken off their record.", "source_ids": ["3:L16"]},
            {"text": "A participant stated the update could be on the record.", "source_ids": ["3:L17"]},
        ]
        notes["issues"].append({"heading": "Reports", "paragraphs": [withheld, *public]})
        with self.assertRaisesRegex(ed.EditorialFailure, "confidential_notes_content"):
            ed.validate_notes(notes, records, "")

        selected, findings = ed.triage_notes(notes, records)
        self.assertEqual(selected["issues"][-1]["paragraphs"], public)
        self.assertEqual(notes["issues"][-1]["paragraphs"], [withheld, *public])
        self.assertEqual(selected["concerns"][-2]["source_ids"], ["3:L12", "3:L13", "3:L14"])
        self.assertEqual(selected["concerns"][-1]["text"], withheld["text"])
        self.assertEqual(findings[0]["code"], "notes_confidential_block_withheld")
        clean = ed.validate_notes(selected, records, "")
        rendered = ed.render_notes(clean, {"items": []})
        self.assertNotIn(withheld["text"], rendered)
        for block in public:
            self.assertIn(block["text"], rendered)

    def test_cue_is_flagged_even_when_the_draft_omits_the_account(self):
        chunks, _, notes = fixture()
        chunks[2]["text"] += "\n[Taylor] Off-the-record: the facility may close.\n[Riley] Let's discuss training."
        selected, findings = ed.triage_notes(notes, ed.source_records(chunks))
        self.assertEqual(selected["concerns"][-1]["source_ids"], ["3:L12"])
        self.assertEqual(selected["concerns"][-1]["category"], "confidentiality")
        self.assertEqual(findings, [])

    def test_direct_wording_is_held_even_if_the_citation_omits_it(self):
        chunks, _, notes = fixture()
        notes["issues"][0]["paragraphs"].append(
            {"text": "Speaking off the record, a participant described the closure.", "source_ids": ["3:L8"]}
        )
        selected, findings = ed.triage_notes(notes, ed.source_records(chunks))
        self.assertEqual(len(selected["issues"][0]["paragraphs"]), 1)
        self.assertEqual(findings[0]["code"], "notes_confidential_block_withheld")


if __name__=="__main__":unittest.main()
