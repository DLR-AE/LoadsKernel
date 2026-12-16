import logging
# The imports of the gui modules are moved into the test such that they are part of the test,
# despite the suggestion by pylint (import-outside-toplevel / C0415)


class TestLoadsCompare():

    def test_gui(self):
        logging.info('Testing Loads Compare')
        from loadscompare import compare
        c = compare.Compare()
        c.test()


class TestModelViewer():

    def test_gui(self):
        logging.info('Testing Model Viewer')
        from modelviewer import view
        m = view.Modelviewer()
        m.test()


class TestResponseViewer():

    def test_gui(self):
        logging.info('Testing Response Viewer')
        from responseviewer import view
        r = view.ResponseViewer()
        r.test()
